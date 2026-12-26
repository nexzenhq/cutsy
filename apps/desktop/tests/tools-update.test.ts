import { expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { zstdCompressSync } from "node:zlib";
import { Store } from "../src/bun/backend/store";
import { Tools, sha256, type Artifact } from "../src/bun/backend/tools";

const artifact = (id: string, url: string, sha: string, entry: string): Artifact => ({
	id,
	version: "1",
	url: pathToFileURL(url).href,
	sha256: sha,
	archive: "tar.zst",
	entry,
	license: "MIT",
	source: "fixture",
});

test("An app update keeps the installed tools working, then replaces them", async () => {
	const root = mkdtempSync(join(tmpdir(), "cutsy-tools-"));
	const store = new Store(join(root, "data"));
	try {
		const release = async (version: string) => {
			const folder = join(root, version);
			mkdirSync(folder);
			for (const name of ["ffmpeg", "ffprobe"])
				writeFileSync(join(folder, name), version);
			const tar = Bun.spawnSync(["tar", "-cf", "-", "-C", root, version]).stdout;
			const file = join(root, `${version}.tar.zst`);
			writeFileSync(file, zstdCompressSync(tar));
			const sha = await sha256(file);
			return ["ffprobe", "ffmpeg"].map((id) =>
				artifact(id, file, sha, `${version}/${id}`),
			);
		};
		const read = (tools: Tools, id: string) => readFileSync(tools.path(id), "utf8");

		// Both tools come from one download, so installing either provides the other.
		const before = new Tools(store, await release("old"));
		await before.install("ffprobe");
		expect(read(before, "ffmpeg")).toBe("old");

		const after = new Tools(store, await release("new"));
		expect(read(after, "ffmpeg")).toBe("old");
		await after.refresh();
		expect(read(after, "ffmpeg")).toBe("new");
		expect(read(after, "ffprobe")).toBe("new");
		// The app was killed while it installed something.
		mkdirSync(join(root, "data/tools/ffprobe.lock"));
		await expect(after.install("ffprobe")).rejects.toThrow("already installing");
		after.clearLocks();
		await after.install("ffprobe");
	} finally {
		store.close();
		rmSync(root, { recursive: true, force: true });
	}
});
