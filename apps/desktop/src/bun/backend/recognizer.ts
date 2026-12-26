import { availableParallelism } from "node:os";
import { dirname, join } from "node:path";
import { z } from "zod";
import type { Tools } from "./tools";

/** Without a usable GPU the model runs on the CPU, leaving two cores for rendering and the UI. */
const THREADS = Math.max(1, Math.min(4, availableParallelism() - 2));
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

	constructor(
		command: string[],
		onClosed: () => void,
		readonly onGPU = false,
	) {
		this.proc = Bun.spawn(command, {
			stdin: "pipe",
			stdout: "pipe",
			stderr: "pipe",
			windowsHide: true,
		});
		this.closed = this.watch().finally(onClosed);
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
				else this.idle = setTimeout(() => this.stop(), IDLE_MS);
			}
		}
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

const recognizers = new Map<string, Recognizer>();
/** Cleared when a graphics driver takes the recognizer down, so the rest runs on the CPU. */
let trustGPU = true;
const installs = new Map<string, Promise<void>>();

/** An update can bring a new engine or model build; fetch it instead of failing the job. */
const ensureInstalled = async (tools: Tools, id: string) => {
	try {
		tools.path(id);
	} catch {
		const install =
			installs.get(id) ?? tools.installTracked(id).finally(() => installs.delete(id));
		installs.set(id, install);
		await install;
	}
};

export type Decode = (
	tools: Tools,
	language: string,
	span: AudioSpan,
	signal: AbortSignal,
) => Promise<SpeechResult>;

/** Decodes one chunk on the shared recognizer for that language, starting it when needed. */
export const decodeSpeech: Decode = async (tools, language, span, signal) => {
	const model = `speech-${language}`;
	// Arabic is an optional download, so a missing Arabic model stays the user's choice.
	if (language === "en") await ensureInstalled(tools, model);
	const modelDir = dirname(tools.path(model));
	await ensureInstalled(tools, "onnxruntime");
	let recognizer = recognizers.get(modelDir);
	if (!recognizer?.alive) {
		const releaseModel = tools.use(model);
		let releaseEngine: (() => void) | undefined;
		const release = () => {
			releaseEngine?.();
			releaseModel();
		};
		try {
			releaseEngine = tools.use("onnxruntime");
			const started = new Recognizer(
				[
					process.execPath,
					ENTRY,
					tools.path("onnxruntime"),
					modelDir,
					String(THREADS),
					trustGPU ? "gpu" : "cpu",
				],
				() => {
					if (recognizers.get(modelDir) === started) recognizers.delete(modelDir);
					release();
				},
				trustGPU,
			);
			recognizer = started;
		} catch (error) {
			release();
			throw error;
		}
		recognizers.set(modelDir, recognizer);
	}
	try {
		return await recognizer.decode(span, signal);
	} catch (error) {
		if (!recognizer.onGPU || !recognizer.crashed) throw error;
		trustGPU = false;
		return decodeSpeech(tools, language, span, signal);
	}
};

/** Stops every recognizer and waits for it to let go of its files. */
export const stopRecognizers = async () => {
	const open = [...recognizers.values()];
	for (const recognizer of open) recognizer.stop();
	await Promise.all(open.map((recognizer) => recognizer.closed));
};
