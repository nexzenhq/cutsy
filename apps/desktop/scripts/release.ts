// Starts the Release workflow on GitHub. Both channels release from `main` (no release branch):
//   bun run release:nightly [--local-mac]        -> nightly prerelease of main now
//   bun run release:stable [bump] [--local-mac]  -> vX.Y.Z of the commit the latest nightly shipped
// Passing `--local-mac` builds macos-arm64 locally in a clean worktree, stages the artifacts in a
// draft GitHub release, and lets CI build Windows, verify, attest, and publish both together.
import { createHash } from "node:crypto";
import {
	copyFileSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	rmSync,
	statSync,
} from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";

const CHANNELS = ["stable", "nightly"] as const;
const BUMPS = ["patch", "minor", "major"] as const;
type Channel = (typeof CHANNELS)[number];
type Bump = (typeof BUMPS)[number];

const isChannel = (value: string | undefined): value is Channel =>
	CHANNELS.some((channel) => channel === value);
const isBump = (value: string | undefined): value is Bump =>
	BUMPS.some((bump) => bump === value);

const rawArgs = Bun.argv.slice(2).filter((arg) => arg !== "--");
const localMac = rawArgs.includes("--local-mac");
const positional = rawArgs.filter((arg) => arg !== "--local-mac");
const [channelArg, bumpArg = "patch"] = positional;

if (!isChannel(channelArg) || positional.length > 2)
	throw new Error("Usage: bun scripts/release.ts <stable|nightly> [bump] [--local-mac]");
if (!isBump(bumpArg)) throw new Error(`Bump must be one of: ${BUMPS.join(", ")}`);

const runOut = (cmd: string[], cwd?: string) => {
	const result = Bun.spawnSync(cmd, { cwd, stderr: "pipe" });
	if (result.exitCode !== 0) {
		const detail = result.stderr.toString().trim();
		throw new Error(`${cmd.join(" ")} failed${detail ? `: ${detail}` : ""}`);
	}
	return result.stdout.toString().trim();
};

const runStep = (cmd: string[], cwd?: string, env?: Record<string, string>) => {
	const result = Bun.spawnSync(cmd, {
		cwd,
		env: env ? { ...process.env, ...env } : process.env,
		stdout: "inherit",
		stderr: "inherit",
	});
	if (result.exitCode !== 0)
		throw new Error(`${cmd.join(" ")} exited with ${result.exitCode}`);
};

const git = (...args: string[]) => runOut(["git", ...args]);
const sha256File = async (path: string) =>
	createHash("sha256")
		.update(await Bun.file(path).bytes())
		.digest("hex");

// CI builds what is on GitHub, so refuse when local main has unpushed or unpulled commits.
git("fetch", "--quiet", "origin", "main");
const localMain = (() => {
	try {
		return git("rev-parse", "--verify", "--quiet", "refs/heads/main");
	} catch {
		return "";
	}
})();
const remoteMain = git("rev-parse", "refs/remotes/origin/main");
if (localMain && localMain !== remoteMain)
	throw new Error("Local main differs from origin/main. Push or pull first.");

const repo = git("remote", "get-url", "origin").replace(/^.*github\.com[:/]|\.git$/g, "");

const resolveNextVersion = async (channel: Channel, bump: Bump, desktopDir: string) => {
	// Query immutable v* tags directly from origin so a moved local `nightly` tag never breaks fetch.
	const tags = git(
		"ls-remote",
		"--tags",
		"--refs",
		"--sort=-v:refname",
		"origin",
		"refs/tags/v[0-9]*",
	)
		.split("\n")
		.map((line) => line.split("\t")[1]?.replace(/^refs\/tags\//, "") ?? "")
		.filter(Boolean);
	const latest = tags[0];
	if (!latest) {
		const content = await Bun.file(join(desktopDir, "src/shared/version.ts")).text();
		const match = content.match(/[0-9]+\.[0-9]+\.[0-9]+/);
		if (!match) throw new Error("Could not read version from src/shared/version.ts");
		return match[0];
	}
	const [major = 0, minor = 0, patch = 0] = latest.slice(1).split(".").map(Number);
	const effective = channel === "nightly" ? "patch" : bump;
	if (effective === "major") return `${major + 1}.0.0`;
	if (effective === "minor") return `${major}.${minor + 1}.0`;
	return `${major}.${minor}.${patch + 1}`;
};

const resolveHutch = () => {
	const fromPath = Bun.which("hutch");
	if (fromPath) return fromPath;
	const fallback = join(homedir(), ".hutch", "bin", "hutch");
	if (existsSync(fallback)) return fallback;
	throw new Error("hutch not found on PATH or ~/.hutch/bin/hutch");
};

const buildAndStageLocalMac = async (channel: Channel, bump: Bump) => {
	if (process.platform !== "darwin" || process.arch !== "arm64")
		throw new Error("--local-mac requires an Apple Silicon Mac (darwin-arm64).");
	const hutch = resolveHutch();
	const repoRoot = git("rev-parse", "--show-toplevel");
	const localDesktop = join(repoRoot, "apps", "desktop");

	let ref = remoteMain;
	if (channel === "stable") {
		const shipped = runOut([
			"gh",
			"api",
			`repos/${repo}/git/ref/tags/nightly`,
			"--jq",
			".object.sha",
		]);
		if (!shipped)
			throw new Error("No nightly has shipped yet, so there is nothing to promote.");
		const status = runOut([
			"gh",
			"api",
			`repos/${repo}/compare/main...${shipped}`,
			"--jq",
			".status",
		]);
		if (status !== "identical" && status !== "behind")
			throw new Error(
				`Nightly commit ${shipped} is not on main (${status}). Ship a new nightly first.`,
			);
		ref = shipped;
	}

	const next = await resolveNextVersion(channel, bump, localDesktop);
	const runNumber =
		channel === "nightly"
			? Number(
					runOut([
						"gh",
						"api",
						`repos/${repo}/actions/workflows/release.yml/runs?per_page=1`,
						"--jq",
						".workflow_runs[0].run_number // 0",
					]),
				) + 1
			: 0;
	const version = channel === "stable" ? next : `${next}-nightly.${runNumber}`;
	const buildEnv = channel === "stable" ? "stable" : "canary";

	const worktree = mkdtempSync(join(tmpdir(), "cutsy-mac-release-"));
	console.log(`Building macos-arm64 ${version} from ${ref.slice(0, 7)} locally...`);
	try {
		runStep(["git", "worktree", "add", "--detach", worktree, ref]);
		const desktop = join(worktree, "apps", "desktop");
		runStep([hutch, "electrobun", "prepare"], desktop);
		runStep(["bun", "install", "--frozen-lockfile"], worktree);

		// Reuse verified bundled darwin-arm64 tools from the local checkout, downloading any missing ones.
		const manifest = (await Bun.file(
			join(desktop, "assets/tool-manifest.json"),
		).json()) as {
			platform?: string;
			url: string;
			sha256: string;
		}[];
		const bundledTools = new Map<string, string>();
		for (const item of manifest) {
			if (item.platform === "darwin-arm64" && item.url.startsWith("bundle:"))
				bundledTools.set(item.url.slice("bundle:".length), item.sha256);
		}
		const toolsDir = join(desktop, "assets/tools");
		mkdirSync(toolsDir, { recursive: true });
		for (const [name, expectedSha] of bundledTools) {
			const target = join(toolsDir, name);
			const cached = join(localDesktop, "assets/tools", name);
			if (existsSync(cached) && (await sha256File(cached)) === expectedSha) {
				copyFileSync(cached, target);
				continue;
			}
			runStep(
				["gh", "release", "download", "tools", "--pattern", name, "--dir", toolsDir],
				desktop,
			);
			const actualSha = await sha256File(target);
			if (actualSha !== expectedSha)
				throw new Error(`Bundled tool ${name} sha256 mismatch: ${actualSha}`);
		}

		await Bun.write(
			join(desktop, "src/shared/version.ts"),
			`export const version = "${version}";\n`,
		);
		const env = {
			CUTSY_CHANNEL: channel,
			CUTSY_RELEASE: "1",
			VERSION: version,
			BUILD_ENV: buildEnv,
		};
		runStep(["bun", "scripts/build.ts"], desktop, env);
		runStep([hutch, "electrobun", "build", `--env=${buildEnv}`], desktop, env);

		const artifactsDir = join(desktop, "artifacts");
		const names = readdirSync(artifactsDir)
			.filter((name) => statSync(join(artifactsDir, name)).isFile())
			.sort();
		if (!names.length) throw new Error("Local macOS build produced no artifacts.");

		const files: Record<string, string> = {};
		for (const name of names) files[name] = await sha256File(join(artifactsDir, name));

		const stageManifest = join(worktree, "macos-stage.json");
		await Bun.write(
			stageManifest,
			`${JSON.stringify({ channel, ref, version, files }, null, 2)}\n`,
		);

		const stageTag = `stage-mac-${ref.slice(0, 7)}-${Date.now()}`;
		const uploadPaths = [
			stageManifest,
			...names.map((name) => resolve(artifactsDir, name)),
		];
		console.log(
			`Staging ${names.length} macOS artifacts to draft release ${stageTag}...`,
		);
		runStep([
			"gh",
			"release",
			"create",
			stageTag,
			"--draft",
			"--target",
			ref,
			"--title",
			`Stage macos-arm64 ${version}`,
			"--notes",
			`Temporary local macos-arm64 build for ${channel} ${version} (${ref}).`,
			...uploadPaths,
		]);
		const stageId = runOut([
			"gh",
			"api",
			`repos/${repo}/releases?per_page=20`,
			"--jq",
			`[.[] | select(.draft and .tag_name == "${stageTag}")][0].id`,
		]);
		if (!/^[0-9]+$/.test(stageId))
			throw new Error(`Could not resolve staged draft release ID for ${stageTag}`);
		return { stageId, version, ref };
	} finally {
		Bun.spawnSync(["git", "worktree", "remove", "--force", worktree], {
			stderr: "ignore",
		});
		rmSync(worktree, { recursive: true, force: true });
	}
};

let staged: { stageId: string; version: string; ref: string } | undefined;
if (localMac) staged = await buildAndStageLocalMac(channelArg, bumpArg);

const dispatchArgs = [
	"gh",
	"workflow",
	"run",
	"release.yml",
	"--ref",
	"main",
	"-f",
	`channel=${channelArg}`,
	"-f",
	`bump=${bumpArg}`,
	...(staged ? ["-f", `macos_stage_id=${staged.stageId}`] : []),
];
const run = Bun.spawnSync(dispatchArgs, { stdout: "inherit", stderr: "inherit" });
if (run.exitCode !== 0) {
	if (staged) {
		Bun.spawnSync(
			["gh", "api", "-X", "DELETE", `repos/${repo}/releases/${staged.stageId}`],
			{
				stderr: "ignore",
			},
		);
	}
	process.exit(run.exitCode);
}

console.log(
	staged
		? `Started ${channelArg} release ${staged.version} (${staged.ref.slice(0, 7)}) with locally built macos-arm64 (draft #${staged.stageId}).`
		: channelArg === "stable"
			? "Started stable release of the commit the latest nightly shipped."
			: `Started nightly release of main@${remoteMain.slice(0, 7)}.`,
);
console.log(`Follow it: https://github.com/${repo}/actions/workflows/release.yml`);
