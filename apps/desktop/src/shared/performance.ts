import { z } from "zod";

/** Slider ranges in GB. The lowest value still fits one step at a time; past the top means no limit. */
export const RAM_LIMIT = { min: 2, max: 8, step: 0.5 };
export const VRAM_LIMIT = { min: 1, max: 4, step: 0.5 };

const limit = ({ min, max }: { min: number; max: number }) =>
	z.union([z.literal(0), z.number().min(min).max(max)]).default(0);

/** Settings that trade speed for a lighter footprint. A limit of 0 means no limit. */
export const performanceSchema = z.object({
	hardwareAcceleration: z.boolean().default(true),
	throttled: z.boolean().default(false),
	ramLimit: limit(RAM_LIMIT),
	vramLimit: limit(VRAM_LIMIT),
});
export type Performance = z.infer<typeof performanceSchema>;
