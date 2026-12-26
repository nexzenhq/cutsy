/**
 * Speech recognizer process. Keeps one model loaded and decodes one chunk at a time, because the
 * encoder already uses the whole GPU (or every thread it was given). Requests arrive as JSON lines on
 * stdin, answers leave as JSON lines on stdout, and it exits when stdin closes so it can never
 * outlive the worker.
 */
import { readdir } from "node:fs/promises";
import { join } from "node:path";
import type { DecodeAnswer, DecodeRequest } from "../bun/backend/recognizer";
import { loadParakeet } from "./parakeet";

const [library, modelDir, threads, device, pace] = process.argv.slice(2);
if (!library || !modelDir) throw new Error("The recognizer needs a library and a model");
const names = await readdir(modelDir);
const model = (part: string) => {
	const name = names.find((file) => file.startsWith(`${part}.`));
	if (!name) throw new Error(`The speech model has no ${part}`);
	return join(modelDir, name);
};
const encoder = model("encoder");
// GPUs run 4-bit weights natively; 8-bit ones would bounce between GPU and CPU.
const gpu = device === "gpu" && encoder.endsWith(".int4.onnx");
const decode = await loadParakeet(
	library,
	{
		encoder,
		decoder: model("decoder"),
		joiner: model("joiner"),
		tokens: model("tokens"),
	},
	{ gpu, threads: Number(threads) },
);

const answer = async ({
	id,
	file,
	start,
	samples,
}: DecodeRequest): Promise<DecodeAnswer> => {
	try {
		const audio = Bun.file(file).slice(start * 2, (start + samples) * 2);
		return { id, result: await decode(new Int16Array(await audio.arrayBuffer())) };
	} catch (error) {
		// A driver can fail long after it loaded. Exiting makes the worker carry on with the CPU.
		if (gpu) throw error;
		return { id, error: String(error) };
	}
};
for await (const line of console) {
	if (!line) continue; // Closing the pipe yields one last empty line.
	const began = performance.now();
	process.stdout.write(
		`${JSON.stringify(await answer(JSON.parse(line) as DecodeRequest))}\n`,
	);
	// Throttled: rest as long as the chunk took, so the GPU is free half of the time.
	if (pace === "rest") await Bun.sleep(performance.now() - began);
}
process.exit(0);
