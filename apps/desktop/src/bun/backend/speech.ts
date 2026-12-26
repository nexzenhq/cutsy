import { rm } from "node:fs/promises";
import { join } from "node:path";
import { decodeSpeech, longestChunk } from "./recognizer";
import { performanceOf } from "./resources";
import type { AudioSpan, Decode, SpeechResult } from "./recognizer";
import type { Media } from "./media";
import type { Tools } from "./tools";
import type { Word } from "../../shared/model";

const RATE = 16000;
const HOP = 800;
/** One chunk decoding and one queued, so the recognizer never waits for the next one. */
const IN_FLIGHT = 2;
/** Streaming 16-bit LE PCM accumulator computing RMS or dB per fixed sample window. */
class PCMWindow {
	private lowByte: number | undefined;
	private count = 0;
	private sum = 0;
	samples = 0;
	readonly values: number[] = [];

	constructor(
		private readonly windowSize: number,
		private readonly toValue: (meanSquare: number) => number,
	) {}

	push(bytes: Uint8Array) {
		let i = 0;
		const len = bytes.length;
		if (this.lowByte !== undefined && len > 0) {
			this.sample(this.lowByte | (bytes[0]! << 8));
			this.lowByte = undefined;
			i = 1;
		}
		for (; i + 1 < len; i += 2) this.sample(bytes[i]! | (bytes[i + 1]! << 8));
		if (i < len) this.lowByte = bytes[i];
	}

	private sample(raw: number) {
		const s = (raw >= 32768 ? raw - 65536 : raw) / 32768;
		this.sum += s * s;
		this.samples++;
		if (++this.count === this.windowSize) {
			this.values.push(this.toValue(this.sum / this.windowSize));
			this.count = 0;
			this.sum = 0;
		}
	}
}

/** Collects frame levels and keeps the PCM, so chunks can be cut without decoding again. */
export class SpeechFrames {
	private readonly acc = new PCMWindow(HOP, Math.sqrt);
	private readonly parts: Uint8Array[] = [];
	push(bytes: Uint8Array) {
		this.acc.push(bytes);
		this.parts.push(bytes);
	}
	result() {
		return {
			frames: this.acc.values,
			samples: this.acc.samples,
			pcm: Buffer.concat(this.parts),
		};
	}
}

export class PCMLevels {
	private readonly acc = new PCMWindow(
		RATE,
		(ms) => 20 * Math.log10(Math.sqrt(ms + 1e-10)),
	);
	push(bytes: Uint8Array) {
		this.acc.push(bytes);
	}
	result() {
		return this.acc.values.length ? [...this.acc.values] : [0];
	}
}

export const readPCM16 = (buffer: ArrayBuffer): Int16Array => {
	const data = new DataView(buffer);
	const tag = (offset: number) =>
		String.fromCharCode(...new Uint8Array(buffer, offset, 4));
	if (buffer.byteLength < 12 || tag(0) !== "RIFF" || tag(8) !== "WAVE")
		throw new Error("The decoded audio is not a WAV file");
	let format = false;
	for (let offset = 12; offset + 8 <= buffer.byteLength;) {
		const size = data.getUint32(offset + 4, true);
		const start = offset + 8;
		if (start + size > buffer.byteLength)
			throw new Error("The decoded audio is truncated");
		if (tag(offset) === "fmt ") {
			if (
				size < 16 ||
				data.getUint16(start, true) !== 1 ||
				data.getUint16(start + 2, true) !== 1 ||
				data.getUint32(start + 4, true) !== RATE ||
				data.getUint16(start + 14, true) !== 16
			)
				throw new Error("Expected mono 16 kHz PCM audio");
			format = true;
		}
		if (tag(offset) === "data") {
			if (!format || size % 2)
				throw new Error("The decoded audio has an invalid sample layout");
			return new Int16Array(buffer.slice(start, start + size));
		}
		offset = start + size + (size % 2);
	}
	throw new Error("The decoded audio has no samples");
};

export const quietChunks = (
	frames: readonly number[],
	samples: number,
	lo: number,
	hi: number,
): [number, number][] => {
	if (!frames.length) return [];
	const chunks: [number, number][] = [];
	let position = 0;
	while (position < samples) {
		if (samples - position <= hi * RATE) {
			chunks.push([position, samples]);
			break;
		}
		const a = Math.floor((position + Math.trunc(lo * RATE)) / HOP);
		const b = Math.floor((position + Math.trunc(hi * RATE)) / HOP);
		let quietest = a;
		for (let i = a + 1; i < b; i++) if (frames[i]! < frames[quietest]!) quietest = i;
		const cut = quietest * HOP + HOP / 2;
		chunks.push([position, cut]);
		position = cut;
	}
	return chunks;
};

export const timedWords = (
	tokens: string[],
	timestamps: number[],
	offset: number,
	end: number,
): Word[] => {
	if (tokens.length !== timestamps.length)
		throw new Error("Speech model returned mismatched token timestamps");
	const words: Word[] = [];
	let gap = false;
	for (let i = 0; i < tokens.length; i++) {
		const token = tokens[i]!.replace(/[ً-ْٰـ]/g, "");
		const piece = token.replaceAll("▁", " ").trim();
		if (!piece) {
			gap = true;
			continue;
		}
		const punctuation = !/[\p{L}\p{N}]/u.test(piece);
		const startsWord = token.startsWith(" ") || token.startsWith("▁") || gap;
		gap = false;
		const start = Math.round((offset + timestamps[i]!) * 100) / 100;
		const finish = Math.round((offset + timestamps[i]! + 0.12) * 100) / 100;
		if ((startsWord && !punctuation) || !words.length)
			words.push({ w: piece, s: start, e: finish });
		else {
			const word = words.at(-1)!;
			word.w += piece;
			word.e = finish;
		}
	}
	if (words.length)
		words.at(-1)!.e = Math.min(words.at(-1)!.e, Math.round(end * 100) / 100);
	return words;
};

/** Collapse duplicate tokens and clamp word durations without filling real pauses. */
export const finishWords = (input: Word[]): Word[] => {
	const words: Word[] = [];
	for (const word of input) {
		const previous = words.at(-1);
		if (previous?.w === word.w && previous.s === word.s) continue;
		words.push({ ...word });
	}
	return words.map((word, index) => {
		const next = words[index + 1]?.s ?? word.e + 0.4;
		return {
			...word,
			e:
				Math.round(
					Math.max(word.s + 0.08, Math.min(next, Math.max(word.e, word.s + 0.6))) * 100,
				) / 100,
		};
	});
};

export class Speech {
	constructor(
		readonly tools: Tools,
		readonly media: Media,
		readonly decode: Decode = decodeSpeech,
	) {}

	async transcribe(
		source: string,
		folder: string,
		duration: number,
		language: string,
		signal: AbortSignal,
		onChunk: (words: Word[], progress: number) => void,
		existing: Word[] = [],
		resumeAt = 0,
		startAt = 0,
		endAt = duration,
	): Promise<Word[]> {
		const spoken = ["en", "ar"].includes(language) ? language : "en";
		signal.throwIfAborted();
		const words = [...existing];
		const analysis = await this.media.speechFrames(
			source,
			signal,
			startAt,
			endAt - startAt,
		);
		signal.throwIfAborted();
		const file = join(folder, `speech-${crypto.randomUUID()}.pcm`);
		const chunks: { offset: number; boundary: number; span: AudioSpan | null }[] = [];
		const longest = longestChunk(performanceOf(this.tools.store), spoken);
		for (const [a, b] of quietChunks(
			analysis.frames,
			analysis.samples,
			longest / 2,
			longest,
		)) {
			if (startAt + b / RATE <= resumeAt) continue;
			const offset = Math.max(startAt + a / RATE, resumeAt);
			const boundary = Math.min(endAt, startAt + b / RATE);
			const length = boundary - offset;
			if (length <= 0) continue;
			const firstFrame = Math.floor((offset - startAt) / 0.05);
			const lastFrame = Math.min(
				analysis.frames.length,
				Math.ceil((boundary - startAt) / 0.05),
			);
			const levels = analysis.frames.slice(firstFrame, lastFrame);
			const rms = Math.sqrt(
				levels.reduce((sum, v) => sum + v * v, 0) / Math.max(1, levels.length),
			);
			const silent = length < 0.3 || rms < 0.003;
			chunks.push({
				offset,
				boundary,
				span: silent
					? null
					: {
							file,
							start: Math.round((offset - startAt) * RATE),
							samples: Math.round(length * RATE),
						},
			});
		}
		const stop = new AbortController();
		const laneSignal = AbortSignal.any([signal, stop.signal]);
		const heard: (SpeechResult | null)[] = [];
		let next = 0;
		let emitted = 0;
		const lane = async () => {
			while (next < chunks.length) {
				laneSignal.throwIfAborted();
				const index = next++;
				const { span } = chunks[index]!;
				heard[index] = span && (await this.decode(this.tools, spoken, span, laneSignal));
				laneSignal.throwIfAborted();
				// Chunks can finish in any order; words and resume progress must stay in order.
				for (; heard[emitted] !== undefined; emitted++) {
					const { offset, boundary } = chunks[emitted]!;
					const result = heard[emitted];
					if (result)
						words.push(...timedWords(result.tokens, result.timestamps, offset, boundary));
					onChunk(words, Math.min(duration, boundary));
				}
			}
		};
		try {
			if (chunks.some((chunk) => chunk.span)) await Bun.write(file, analysis.pcm);
			const lanes = Array.from({ length: IN_FLIGHT }, lane);
			try {
				await Promise.all(lanes);
			} finally {
				stop.abort();
				await Promise.allSettled(lanes);
			}
		} finally {
			await rm(file, { force: true });
		}
		signal.throwIfAborted();
		return finishWords(words);
	}
}
