import { beforeEach, expect, test } from "bun:test";
import { reserve, type Cost } from "../src/bun/backend/resources";
import type { Store } from "../src/bun/backend/store";

const settings = new Map<string, unknown>();
const store = {
	get: (key: string, fallback: unknown) => settings.get(key) ?? fallback,
} as unknown as Store;
beforeEach(() => settings.clear());

/** Whether the step got its room within a few polls. */
const starts = async (cost: Cost) => {
	const stop = new AbortController();
	const waiting = reserve(store, cost, stop.signal).catch(() => undefined);
	const release = await Promise.race([waiting, Bun.sleep(250).then(() => undefined)]);
	stop.abort();
	return release;
};
const speech = { ram: 1000, vram: 1000 };
const render = { ram: 500, vram: 200, render: true };

test("The RAM limit makes a render wait for speech, and lifting it lets the render start", async () => {
	settings.set("ramLimit", 2);
	const release = await reserve(store, speech);
	try {
		expect(await starts(render)).toBeUndefined();
		const waiting = reserve(store, render);
		settings.set("ramLimit", 0);
		(await waiting)();
	} finally {
		release();
	}
});

test("A step bigger than the limit still runs when nothing else does", async () => {
	settings.set("ramLimit", 2);
	const release = await starts({ ram: 9000, vram: 9000 });
	expect(release).toBeDefined();
	release?.();
});

test("Waiting for memory asks idle speech to give its memory back", async () => {
	settings.set("vramLimit", 1);
	const release = await reserve(store, { ...speech, giveUp: () => release() });
	(await reserve(store, render))();
});

test("Throttled mode renders one clip at a time but keeps speech going", async () => {
	settings.set("throttled", true);
	const release = await reserve(store, render);
	try {
		expect(await starts(render)).toBeUndefined();
		const speaking = await starts(speech);
		expect(speaking).toBeDefined();
		speaking?.();
	} finally {
		release();
	}
});
