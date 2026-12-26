import { expect, test } from "bun:test";
import { mkdtemp, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Media } from "../src/bun/backend/media";
import { Recognizer, type Decode } from "../src/bun/backend/recognizer";
import { Speech, SpeechFrames } from "../src/bun/backend/speech";
import type { Tools } from "../src/bun/backend/tools";

const RATE = 16000;
const SECONDS = 160;

// 140 s of "speech" whose sample value is its own second, then 20 s of silence.
const pcm = new Int16Array(SECONDS * RATE).map((_, i) =>
	i < 140 * RATE ? 1000 + Math.floor(i / RATE) : 0,
);
const media = {
	speechFrames: async () => {
		const frames = new SpeechFrames();
		frames.push(new Uint8Array(pcm.buffer));
		return frames.result();
	},
} as unknown as Media;

const tools = {
	store: { get: <T>(_key: string, fallback: T) => fallback },
} as unknown as Tools;

const transcribe = async (decode: Decode, progress: number[] = []) => {
	const folder = await mkdtemp(join(tmpdir(), "cutsy-speech-"));
	try {
		const words = await new Speech(tools, media, decode).transcribe(
			"/in.mp4",
			folder,
			SECONDS,
			"en",
			new AbortController().signal,
			(_, at) => progress.push(at),
		);
		return { words, left: await readdir(folder) };
	} finally {
		await rm(folder, { recursive: true, force: true });
	}
};

test("Speech keeps words in order when chunks finish out of order", async () => {
	let calls = 0;
	const progress: number[] = [];
	const { words, left } = await transcribe(async (_tools, _language, span) => {
		const slow = calls++ === 0;
		const audio = new Int16Array(
			await Bun.file(span.file)
				.slice(span.start * 2, (span.start + span.samples) * 2)
				.arrayBuffer(),
		);
		if (slow) await Bun.sleep(30);
		return { tokens: [`▁${audio[0]! - 1000}`], timestamps: [0] };
	}, progress);

	// Every word names the second its audio was cut from, so this checks cuts, order and offsets.
	expect(words).toHaveLength(calls);
	expect(calls).toBeGreaterThan(4);
	for (const word of words) expect(Math.floor(word.s)).toBe(Number(word.w));
	expect(progress).toEqual(progress.toSorted((a, b) => a - b));
	expect(progress.at(-1)).toBe(SECONDS);
	// Silence reports progress but is never decoded.
	expect(progress.length).toBeGreaterThan(calls);
	expect(left).toEqual([]);
});

test("Speech cancels the other chunks when one fails", async () => {
	let active = 0;
	let calls = 0;
	const failing = transcribe(async (_tools, _language, _span, signal) => {
		if (calls++ === 0) {
			await Bun.sleep(5);
			throw new Error("recognizer crashed");
		}
		active++;
		await new Promise<void>((resolve) =>
			signal.addEventListener("abort", () => resolve(), { once: true }),
		);
		active--;
		throw signal.reason;
	});
	await expect(failing).rejects.toThrow("recognizer crashed");
	expect(active).toBe(0);
});

// Stands in for the recognizer process: echoes the start sample, hangs on 1, dies on 2.
const fake = `for await (const line of console) {
	const { id, start } = JSON.parse(line);
	if (start === 2) { console.error("model is broken"); process.exit(3); }
	if (start !== 1) console.log(JSON.stringify({ id, result: { tokens: [String(start)], timestamps: [0] } }));
}`;
const span = (start: number) => ({ file: "", start, samples: 1 });

test("A cancelled chunk only stops the recognizer when no other job needs it", async () => {
	const recognizer = new Recognizer([process.execPath, "-e", fake], () => {});
	const first = new AbortController();
	const second = new AbortController();
	const cancelled = recognizer.decode(span(1), first.signal);
	const waiting = recognizer.decode(span(1), second.signal);
	first.abort();
	await expect(cancelled).rejects.toThrow();
	expect(recognizer.alive).toBe(true);
	expect((await recognizer.decode(span(7), new AbortController().signal)).tokens).toEqual(
		["7"],
	);
	second.abort();
	await expect(waiting).rejects.toThrow();
	await recognizer.closed;
	expect(recognizer.alive).toBe(false);
});

test("A crashed recognizer fails every waiting chunk with its reason", async () => {
	let closed = false;
	const recognizer = new Recognizer(
		[process.execPath, "-e", fake],
		() => (closed = true),
	);
	const { signal } = new AbortController();
	const results = await Promise.allSettled([
		recognizer.decode(span(1), signal),
		recognizer.decode(span(2), signal),
	]);
	for (const result of results)
		expect(String((result as PromiseRejectedResult).reason)).toContain("model is broken");
	await recognizer.closed;
	expect(closed).toBe(true);
});
