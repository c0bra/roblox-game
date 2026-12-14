import { join, resolve } from "node:path";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import page from "./index.html";
import { digest, validated } from "../draft";
import { systemProcessRunner } from "../../chart-pipeline/src/process-runner";
import { openProject } from "../intake";
import { makeTrial } from "./trial";

const folder = resolve(Bun.argv[2] ?? "content/projects/blackened-crown");
const project = await openProject(folder);
const raw = await Bun.file(join(folder, "authoring-draft.json")).json();
const draft = validated(raw, raw, project.durationUs);
const trial = makeTrial(draft, project.durationUs / 1e6);
const revision = digest(draft);
const { FFMPEG = "ffmpeg" } = process.env;
const scratch = await mkdtemp(join(tmpdir(), "bands-battle-dodge-"));
let clip: ArrayBuffer;
try {
	const wav = join(scratch, "excerpt.wav");
	await systemProcessRunner.text([
		FFMPEG, "-v", "error", "-nostdin", "-i", resolve(folder, project.master),
		"-ss", String(trial.start), "-t", String(trial.end - trial.start),
		"-vn", "-acodec", "pcm_s16le", "-ar", "44100", wav,
	]);
	clip = await Bun.file(wav).arrayBuffer();
} finally {
	await rm(scratch, { recursive: true, force: true });
}
const server = Bun.serve({
	hostname: "127.0.0.1", port: Number(process.env["PLAYTEST_PORT"] ?? 0),
	routes: {
		"/": page,
		"/trial.json": () => Response.json({ ...trial, title: project.title, revision }),
		"/music.wav": () => new Response(clip, { headers: { "Content-Type": "audio/wav" } }),
	},
});
console.log("First-dodge playtest: " + server.url + " · draft " + revision.slice(0, 12));
