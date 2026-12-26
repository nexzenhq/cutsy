/** Keeps video work inside the limits from Settings, Performance. */
import { constants, setPriority } from "node:os";
import { performanceSchema } from "../../shared/performance";
import type { Performance } from "../../shared/performance";
import { abortableDelay } from "./ai/helpers";
import type { Store } from "./store";

export const performanceOf = (store: Pick<Store, "get">): Performance =>
	performanceSchema.parse({
		hardwareAcceleration: store.get("hardwareAcceleration", undefined),
		throttled: store.get("throttled", undefined),
		ramLimit: store.get("ramLimit", undefined),
		vramLimit: store.get("vramLimit", undefined),
	});

/** What a heavy step uses at its peak, in MB. */
export interface Cost {
	ram: number;
	vram: number;
	render?: boolean;
	/** Asked to stop early when another step needs the memory. */
	giveUp?: () => void;
}

/** The app window, the worker and the small helpers that always run. */
const BASE_MB = 700;
const held = new Set<Cost>();

const within = (megabytes: number, gigabytes: number) =>
	!gigabytes || megabytes <= gigabytes * 1024;

/** Whether a step may start now. A step with nothing beside it always may, or work would never finish. */
export const hasRoom = (store: Store, cost: Cost) => {
	const others = [...held];
	if (!others.length) return true;
	const { throttled, ramLimit, vramLimit } = performanceOf(store);
	const total = (key: "ram" | "vram") =>
		others.reduce((sum, other) => sum + other[key], cost[key]);
	if (!within(BASE_MB + total("ram"), ramLimit) || !within(total("vram"), vramLimit)) {
		for (const other of others) other.giveUp?.();
		return false;
	}
	return !(throttled && cost.render && others.some((other) => other.render));
};

/** Waits for room, then holds it until the returned function is called. */
export const reserve = async (store: Store, cost: Cost, signal?: AbortSignal) => {
	signal?.throwIfAborted();
	while (!hasRoom(store, cost)) await abortableDelay(100, signal);
	held.add(cost);
	return () => {
		held.delete(cost);
	};
};

/** Set by the worker while throttled, so its helpers only get the CPU time other apps leave. */
export const background = { on: false };

export const yieldToOtherApps = (pid: number) => {
	if (!background.on) return;
	try {
		setPriority(pid, constants.priority.PRIORITY_BELOW_NORMAL);
	} catch {
		// It already finished.
	}
};
