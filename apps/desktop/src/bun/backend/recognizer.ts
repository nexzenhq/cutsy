import { availableParallelism } from "node:os";
import { dirname, join } from "node:path";
import { z } from "zod";
import type { Performance } from "../../shared/performance";
import { performanceOf, reserve, yieldToOtherApps, type Cost } from "./resources";
import type { Tools } from "./tools";
import { abortable } from "./util";

/** On the CPU, leave two cores for rendering and the UI. */
const THREADS = Math.max(1, Math.min(4, availableParallelism() - 2));
const THROTTLED_THREADS = Math.min(2, THREADS);
/** Keeps the model loaded between blocks and live windows, then gives the memory back. */
const IDLE_MS = 30000;
const DECODE_TIMEOUT_MS = 300000;

const ENTRY = import.meta.path.endsWith(".ts")
	? join(import.meta.dir, "../../worker/recognizer.ts")
	: join(import.meta.dir, "recognizer.js");

/** A stretch of a raw mono 16 kHz 16-bit PCM file, counted in samples. */
export interface AudioSpan {
	file: string;
	start: number;
	samples: number;
}
export type DecodeRequest = AudioSpan & { id: number };
export type DecodeAnswer = { id: number; result?: unknown; error?: string };

const resultSchema = z.object({
	tokens: z.array(z.string()),
	timestamps: z.array(z.number()),
});
export type SpeechResult = z.infer<typeof resultSchema>;
const answerSchema = z.object({
	id: z.number(),
	result: resultSchema.optional(),
	error: z.string().optional(),
});

interface Pending {
	resolve: (result: SpeechResult) => void;
	reject: (error: unknown) => void;
}

/** One recognizer process and the requests it still owes an answer. */
export class Recognizer {
	private readonly proc;
	private readonly pending = new Map<number, Pending>();
	private nextId = 0;
	private idle: ReturnType<typeof setTimeout> | undefined;
	private errors = "";
	private stopped = false;
	private ended = false;
	readonly closed: Promise<void>;

	constructor(command: string[], onClosed: () => void) {
		this.proc = Bun.spawn(command, {
			stdin: "pipe",
			stdout: "pipe",
			stderr: "pipe",
			windowsHide: true,
		});
		yieldToOtherApps(this.proc.pid);
		this.closed = this.watch().finally(onClosed);
		this.stopWhenIdle();
	}

	private stopWhenIdle() {
		clearTimeout(this.idle);
		this.idle = setTimeout(() => this.stop(), IDLE_MS);
	}

	private async watch() {
		const readErrors = async () => {
			const decoder = new TextDecoder();
			for await (const bytes of this.proc.stderr)
				this.errors = (this.errors + decoder.decode(bytes, { stream: true })).slice(
					-2000,
				);
		};
		const readAnswers = async () => {
			const decoder = new TextDecoder();
			let partial = "";
			for await (const bytes of this.proc.stdout) {
				const lines = (partial + decoder.decode(bytes, { stream: true })).split("\n");
				partial = lines.pop()!;
				for (const line of lines) if (line.startsWith('{"id"')) this.answer(line);
			}
		};
		try {
			await Promise.all([readErrors(), readAnswers(), this.proc.exited]);
		} catch (error) {
			this.errors ||= String(error);
			this.stop();
			await this.proc.exited;
		}
		this.ended = true;
		clearTimeout(this.idle);
		const error = new Error(this.errors.trim() || "The speech engine stopped");
		for (const request of this.pending.values()) request.reject(error);
		this.pending.clear();
	}

	private answer(line: string) {
		const { id, result, error } = answerSchema.parse(JSON.parse(line));
		const request = this.pending.get(id);
		if (result) request?.resolve(result);
		else request?.reject(new Error(error ?? "The speech engine gave no answer"));
	}

	async decode(span: AudioSpan, signal: AbortSignal): Promise<SpeechResult> {
		signal.throwIfAborted();
		clearTimeout(this.idle);
		const id = this.nextId++;
		const { promise, resolve, reject } = Promise.withResolvers<SpeechResult>();
		this.pending.set(id, { resolve, reject });
		const handleAbort = () => reject(signal.reason);
		signal.addEventListener("abort", handleAbort, { once: true });
		const timer = setTimeout(() => {
			reject(new Error("The speech engine timed out"));
			this.stop();
		}, DECODE_TIMEOUT_MS);
		try {
			this.proc.stdin.write(`${JSON.stringify({ ...span, id })}\n`);
			this.proc.stdin.flush();
			return await promise;
		} finally {
			clearTimeout(timer);
			signal.removeEventListener("abort", handleAbort);
			this.pending.delete(id);
			if (!this.pending.size) {
				// Nobody else needs the chunks a cancelled job left behind, so stop the work at once.
				if (signal.aborted) this.stop();
				else this.stopWhenIdle();
			}
		}
	}

	/** Gives the model's memory back early, unless a chunk still needs it. */
	stopIfIdle() {
		if (!this.pending.size) this.stop();
	}

	/** The process died by itself instead of being stopped. */
	get crashed() {
		return !this.stopped && this.ended;
	}

	get alive() {
		return !this.stopped && !this.ended;
	}

	stop() {
		this.stopped = true;
		this.proc.kill();
	}
}

const recognizers = new Map<string, Promise<Recognizer>>();
const open = new Set<Recognizer>();
/** Cleared when the GPU or its driver fails, so the rest runs on the CPU. */
let trustGPU = true;
const installs = new Map<string, Promise<void>>();

const isInstalled = (tools: Tools, id: string) => {
	try {
		tools.path(id);
		return true;
	} catch {
		return false;
	}
};

/** An update can bring a new engine or model build; fetch it instead of failing the job. */
const ensureInstalled = async (tools: Tools, id: string) => {
	if (isInstalled(tools, id)) return;
	const install =
		installs.get(id) ?? tools.installTracked(id).finally(() => installs.delete(id));
	installs.set(id, install);
	await install;
};

/** The English model built for CPUs is twice as fast there, but only worth its download without a GPU. */
const CPU_MODEL = "speech-en-cpu";
let cpuModelDownload: Promise<void> | undefined;
const quitting = new AbortController();

/** Which model to load. The CPU one downloads in the background while the standard one does the work. */
const modelFor = async (tools: Tools, language: string, gpu: boolean) => {
	// Arabic is an optional download, so a missing Arabic model stays the user's choice.
	if (language !== "en") return `speech-${language}`;
	if (!gpu) {
		if (isInstalled(tools, CPU_MODEL)) return CPU_MODEL;
		cpuModelDownload ??= tools
			.installTracked(CPU_MODEL, quitting.signal)
			.catch((error) => console.error(`No CPU speech model: ${String(error)}`));
	}
	await ensureInstalled(tools, "speech-en");
	return "speech-en";
};

/** GPU memory in MB for the longest chunk, in seconds. Shorter chunks need less but give less context. */
const GPU_CHUNKS = [
	{ seconds: 24, vram: 1750 },
	{ seconds: 16, vram: 1350 },
	{ seconds: 8, vram: 1000 },
	{ seconds: 5, vram: 600 },
];
/** Room for one hardware video encode beside speech. */
const ENCODE_VRAM = 200;

const gpuChunk = ({ vramLimit }: Performance) =>
	GPU_CHUNKS.find(({ vram }) => !vramLimit || vram + ENCODE_VRAM <= vramLimit * 1024) ??
	GPU_CHUNKS.at(-1)!;

/** Only the English model has a build that GPUs run well. */
const usesGPU = ({ hardwareAcceleration }: Performance, language: string) =>
	hardwareAcceleration && trustGPU && language === "en";

export const longestChunk = (settings: Performance, language: string) =>
	usesGPU(settings, language) ? gpuChunk(settings).seconds : GPU_CHUNKS[0]!.seconds;

const speechCost = (settings: Performance, gpu: boolean): Cost => {
	if (!gpu) return { ram: 1000, vram: 0 };
	// Apple silicon has one pool of memory, so the GPU's share counts as RAM there.
	if (process.platform === "darwin") return { ram: 750, vram: 0 };
	return { ram: 550, vram: gpuChunk(settings).vram };
};

export type Decode = (
	tools: Tools,
	language: string,
	span: AudioSpan,
	signal: AbortSignal,
) => Promise<SpeechResult>;

/** Starts a recognizer once there is room for its model, holding the tools it uses until it closes. */
const start = async (tools: Tools, model: string, args: string[], cost: Cost) => {
	let recognizer: Recognizer | undefined;
	const held = [
		await reserve(tools.store, { ...cost, giveUp: () => recognizer?.stopIfIdle() }),
	];
	const release = () => {
		for (const free of held) free();
	};
	try {
		held.push(tools.use(model), tools.use("onnxruntime"));
		const started = new Recognizer([process.execPath, ENTRY, ...args], () => {
			open.delete(started);
			release();
		});
		recognizer = started;
		open.add(started);
		return started;
	} catch (error) {
		release();
		throw error;
	}
};

/** Decodes one chunk on the shared recognizer for these settings, starting it when needed. */
export const decodeSpeech: Decode = async (tools, language, span, signal) => {
	const settings = performanceOf(tools.store);
	const gpu = usesGPU(settings, language);
	const model = await modelFor(tools, language, gpu);
	await ensureInstalled(tools, "onnxruntime");
	const args = [
		tools.path("onnxruntime"),
		dirname(tools.path(model)),
		String(settings.throttled ? THROTTLED_THREADS : THREADS),
		gpu ? "gpu" : "cpu",
		settings.throttled ? "rest" : "",
	];
	// A changed setting starts a new recognizer; the old one stops by itself once it is idle.
	const key = args.join("\n");
	let starting = recognizers.get(key);
	if (!starting) {
		starting = start(tools, model, args, speechCost(settings, gpu));
		recognizers.set(key, starting);
	}
	const forget = () => {
		if (recognizers.get(key) === starting) recognizers.delete(key);
	};
	let recognizer: Recognizer;
	try {
		recognizer = await abortable(starting, signal);
	} catch (error) {
		if (!signal.aborted) forget();
		throw error;
	}
	if (!recognizer.alive) {
		forget();
		return decodeSpeech(tools, language, span, signal);
	}
	try {
		return await recognizer.decode(span, signal);
	} catch (error) {
		if (!gpu || !recognizer.crashed) throw error;
		console.error(`GPU speech failed, using the CPU: ${String(error)}`);
		trustGPU = false;
		return decodeSpeech(tools, language, span, signal);
	}
};

/** Stops every recognizer and waits for it to let go of its files. */
export const stopRecognizers = async () => {
	quitting.abort();
	const running = [...open];
	for (const recognizer of running) recognizer.stop();
	await Promise.all([cpuModelDownload, ...running.map(({ closed }) => closed)]);
};
