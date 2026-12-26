/**
 * Runs NeMo transducer speech models (Parakeet TDT and FastConformer RNNT) on ONNX Runtime: audio
 * to log-mel frames, frames to encoder output, then a greedy search for timed tokens. The encoder is
 * nearly all the work, so it goes to the GPU when there is one; the tiny search stays on the CPU.
 */
import { createRequire } from "node:module";
import { Tensor } from "onnxruntime-common";
import type { InferenceSession, TensorConstructor } from "onnxruntime-common";

const RATE = 16000;
const FFT = 512;
const WINDOW = 400;
const HOP = 160;
const BINS = FFT / 2 + 1;
/** Seconds of audio behind one encoder step: 8x subsampled 10 ms frames. */
const STEP_SECONDS = 0.08;
/** Stops the search from emitting tokens forever at one step on odd audio. */
const MAX_TOKENS_PER_STEP = 10;

/** Slaney-scale mel filters. Each covers only a few bins, so only those are kept. */
const melFilters = (bands: number) => {
	const linear = 200 / 3;
	const knee = 1000 / linear;
	const log = Math.log(6.4) / 27;
	const toMel = (hz: number) =>
		hz < 1000 ? hz / linear : knee + Math.log(hz / 1000) / log;
	const toHz = (mel: number) =>
		mel < knee ? mel * linear : 1000 * Math.exp(log * (mel - knee));
	const top = toMel(RATE / 2);
	const edge = (i: number) => toHz((top * i) / (bands + 1));
	return Array.from({ length: bands }, (_, band) => {
		const [low, mid, high] = [edge(band), edge(band + 1), edge(band + 2)];
		const weights = Array.from({ length: BINS }, (_bin, bin) => {
			const hz = (bin * RATE) / FFT;
			const height = Math.min((hz - low) / (mid - low), (high - hz) / (high - mid));
			return (Math.max(0, height) * 2) / (high - low);
		});
		const first = Math.max(
			0,
			weights.findIndex((weight) => weight > 0),
		);
		return { first, weights: weights.filter((weight) => weight > 0) };
	});
};

const hann = Float64Array.from(
	{ length: WINDOW },
	(_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (WINDOW - 1)),
);
const cosines = Float64Array.from({ length: FFT / 2 }, (_, i) =>
	Math.cos((2 * Math.PI * i) / FFT),
);
const sines = Float64Array.from({ length: FFT / 2 }, (_, i) =>
	Math.sin((-2 * Math.PI * i) / FFT),
);
const bitReversed = Uint16Array.from({ length: FFT }, (_, i) => {
	let reversed = 0;
	for (let bit = 1; bit < FFT; bit *= 2) reversed = reversed * 2 + (i & bit ? 1 : 0);
	return reversed;
});

/** In-place radix-2 FFT; the input must already be in bit-reversed order. */
const fft = (re: Float64Array, im: Float64Array) => {
	for (let size = 2; size <= FFT; size *= 2) {
		const half = size / 2;
		const stride = FFT / size;
		for (let start = 0; start < FFT; start += size)
			for (let k = 0; k < half; k++) {
				const a = start + k;
				const b = a + half;
				const c = cosines[k * stride]!;
				const s = sines[k * stride]!;
				const x = re[b]! * c - im[b]! * s;
				const y = re[b]! * s + im[b]! * c;
				re[b] = re[a]! - x;
				im[b] = im[a]! - y;
				re[a]! += x;
				im[a]! += y;
			}
	}
};

/** The models' input: log-mel frames with each band normalized, laid out band by band. */
export const melFeatures = (pcm: Int16Array, filters: ReturnType<typeof melFilters>) => {
	const frames = Math.floor(pcm.length / HOP) + 1;
	const data = new Float32Array(filters.length * frames);
	const re = new Float64Array(FFT);
	const im = new Float64Array(FFT);
	const power = new Float64Array(BINS);
	for (let frame = 0; frame < frames; frame++) {
		re.fill(0);
		im.fill(0);
		for (let i = 0; i < WINDOW; i++) {
			const at = frame * HOP - WINDOW / 2 + i;
			if (at < 0 || at >= pcm.length) continue;
			const emphasized = pcm[at]! - (at ? 0.97 * pcm[at - 1]! : 0);
			re[bitReversed[i + (FFT - WINDOW) / 2]!] = (emphasized / 32768) * hann[i]!;
		}
		fft(re, im);
		for (let bin = 0; bin < BINS; bin++) power[bin] = re[bin]! ** 2 + im[bin]! ** 2;
		filters.forEach(({ first, weights }, band) => {
			let sum = 0;
			for (let i = 0; i < weights.length; i++) sum += weights[i]! * power[first + i]!;
			data[band * frames + frame] = Math.log(sum + 2 ** -24);
		});
	}
	// NeMo leaves the last, half-empty frame out of the statistics and blanks it.
	const length = Math.max(2, frames - 1);
	for (let start = 0; start < data.length; start += frames) {
		const band = data.subarray(start, start + frames);
		let mean = 0;
		for (let i = 0; i < length; i++) mean += band[i]! / length;
		let variance = 0;
		for (let i = 0; i < length; i++) variance += (band[i]! - mean) ** 2 / (length - 1);
		const scale = 1 / (Math.sqrt(variance) + 1e-5);
		for (let i = 0; i < frames; i++) band[i] = i < length ? (band[i]! - mean) * scale : 0;
	}
	return { data, frames, length };
};

interface NativeSession {
	loadModel(path: string, options: InferenceSession.SessionOptions): Promise<void>;
	run(
		feeds: Record<string, Tensor>,
		fetches: Record<string, null>,
		options: object,
	): Record<string, Tensor>;
	dispose(): void;
	readonly inputMetadata: { name: string; shape: number[] }[];
	readonly outputMetadata: { name: string }[];
}
interface NativeRuntime {
	InferenceSession: new () => NativeSession;
	initOrtOnce(logLevel: number, tensor: TensorConstructor, isMainThread: boolean): void;
}

/** Runs a session with inputs and outputs in the order the model declares them. */
const run = (session: NativeSession, ...inputs: Tensor[]) => {
	const feeds = Object.fromEntries(
		session.inputMetadata.map(({ name }, i) => [name, inputs[i]!]),
	);
	const names = session.outputMetadata.map(({ name }) => name);
	const outputs = session.run(feeds, Object.fromEntries(names.map((n) => [n, null])), {});
	return names.map((name) => outputs[name]!);
};

const indexOfMax = (values: Float32Array, from: number, to: number) => {
	let best = from;
	for (let i = from + 1; i < to; i++) if (values[i]! > values[best]!) best = i;
	return best;
};

export interface ModelFiles {
	encoder: string;
	decoder: string;
	joiner: string;
	tokens: string;
}

export const loadParakeet = async (
	library: string,
	files: ModelFiles,
	{ gpu, threads }: { gpu: boolean; threads: number },
) => {
	const native = createRequire(import.meta.url)(library) as NativeRuntime;
	native.initOrtOnce(3, Tensor, true);
	const open = async (path: string, options: InferenceSession.SessionOptions) => {
		const session = new native.InferenceSession();
		// The runtime's memory pool only ever grows as chunk lengths vary, so it stays off.
		await session.loadModel(path, {
			enableCpuMemArena: false,
			enableMemPattern: false,
			interOpNumThreads: 1,
			...options,
		});
		return session;
	};
	const openOnCPU = () =>
		open(files.encoder, { executionProviders: ["cpu"], intraOpNumThreads: threads });
	const openOnGPU = () =>
		open(files.encoder, {
			// Chunk lengths vary, so buffers kept for reuse would rarely fit and double GPU memory.
			executionProviders: [{ name: "webgpu", storageBufferCacheMode: "lazyRelease" }],
			intraOpNumThreads: 1,
		});
	let onGPU = gpu;
	let encoder = gpu
		? await openOnGPU().catch((error: unknown) => {
				console.error(`GPU unavailable, using the CPU: ${String(error)}`);
				onGPU = false;
				return openOnCPU();
			})
		: await openOnCPU();
	const small = { executionProviders: ["cpu"], intraOpNumThreads: 1 };
	const decoder = await open(files.decoder, small);
	const joiner = await open(files.joiner, small);
	const vocabulary = (await Bun.file(files.tokens).text())
		.split(/\r?\n/)
		.filter(Boolean)
		.map((line) => line.slice(0, line.lastIndexOf(" ")));
	const blank = vocabulary.length - 1;

	const filters = melFilters(encoder.inputMetadata[0]!.shape[1]!);
	const encode = (pcm: Int16Array) => {
		const { data, frames, length } = melFeatures(pcm, filters);
		const [output, steps] = run(
			encoder,
			new Tensor("float32", data, [1, filters.length, frames]),
			new Tensor("int64", BigInt64Array.of(BigInt(length)), [1]),
		);
		const values = output!.data as Float32Array;
		if (Number.isNaN(values[0])) throw new Error("The speech model returned no numbers");
		const [, width, stride] = output!.dims as [number, number, number];
		return { values, width, stride, steps: Number((steps!.data as BigInt64Array)[0]) };
	};
	/** A driver can fail long after it loaded, so a GPU error moves the rest of the job to the CPU. */
	const encodeSafely = async (pcm: Int16Array) => {
		try {
			return encode(pcm);
		} catch (error) {
			if (!onGPU) throw error;
			console.error(`GPU failed, using the CPU: ${String(error)}`);
			onGPU = false;
			encoder.dispose();
			encoder = await openOnCPU();
			return encode(pcm);
		}
	};

	const one = new Tensor("int32", [1], [1]);
	const predict = (token: number, hidden: Tensor, cell: Tensor) => {
		const target = new Tensor("int32", [token], [1, 1]);
		const [output, , nextHidden, nextCell] = run(decoder, target, one, hidden, cell);
		return { output: output!, hidden: nextHidden!, cell: nextCell! };
	};
	const [layers, , size] = decoder.inputMetadata[2]!.shape as [number, number, number];
	const zeros = () =>
		new Tensor("float32", new Float32Array(layers * size), [layers, 1, size]);
	const start = predict(blank, zeros(), zeros());

	return async (pcm: Int16Array) => {
		const { values, width, stride, steps } = await encodeSafely(pcm);
		const tokens: string[] = [];
		const timestamps: number[] = [];
		const frame = new Float32Array(width);
		const frameTensor = new Tensor("float32", frame, [1, width, 1]);
		let state = start;
		let held = 0;
		for (let step = 0; step < steps;) {
			for (let i = 0; i < width; i++) frame[i] = values[i * stride + step]!;
			const scores = run(joiner, frameTensor, state.output)[0]!.data as Float32Array;
			const token = indexOfMax(scores, 0, blank + 1);
			// TDT models also score how many steps to skip; RNNT models only move on after a blank.
			const hasDurations = scores.length > blank + 1;
			let skip = hasDurations
				? indexOfMax(scores, blank + 1, scores.length) - blank - 1
				: 0;
			if (token === blank) skip = Math.max(1, skip);
			else {
				tokens.push(vocabulary[token]!);
				timestamps.push(step * STEP_SECONDS);
				state = predict(token, state.hidden, state.cell);
			}
			held = skip ? 0 : held + 1;
			if (held === MAX_TOKENS_PER_STEP) {
				skip = 1;
				held = 0;
			}
			step += skip;
		}
		return { tokens, timestamps };
	};
};
