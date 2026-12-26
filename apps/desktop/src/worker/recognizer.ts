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

const [library, modelDir, threads, device] = process.argv.slice(2);
if (!library || !modelDir) throw new Error("The recognizer needs a library and a model");
const names = await readdir(modelDir);
const model = (part: string) => {
	const name = names.find((file) => file.startsWith(`${part}.`));
	if (!name) throw new Error(`The speech model has no ${part}`);
	return join(modelDir, name);
};
const encoder = model("encoder");
const decode = await loadParakeet(
	library,
	{
		encoder,
		decoder: model("decoder"),
		joiner: model("joiner"),
		tokens: model("tokens"),
	},
	// GPUs run 4-bit weights natively; 8-bit ones would bounce between GPU and CPU.
	{ gpu: device === "gpu" && encoder.endsWith(".int4.onnx"), threads: Number(threads) },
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
		return { id, error: String(error) };
	}
};
for await (const line of console) {
	if (!line) continue; // Closing the pipe yields one last empty line.
	process.stdout.write(
		`${JSON.stringify(await answer(JSON.parse(line) as DecodeRequest))}\n`,
	);
}
process.exit(0);
