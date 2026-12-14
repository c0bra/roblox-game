import { mkdir } from "node:fs/promises";
import { join, resolve } from "node:path";
import { $ } from "bun";
import { z } from "zod";
import { digest, validated } from "../draft";
import { openProject } from "../intake";
import { approachSeconds, makeTrial, travelSeconds } from "./trial";

const root = resolve(import.meta.dir, "../../..");
const folder = join(root, "content/projects/blackened-crown");
const output = join(root, "build/playtests/blackened-crown");
const config = z.object({
	studioPlaytestMaster: z.object({
		assetId: z.string().regex(/^[1-9]\d*$/),
		sha256: z.string().regex(/^[0-9a-f]{64}$/),
	}),
}).parse(await Bun.file(join(folder, "project.json")).json());
const project = await openProject(folder);
const binding = config.studioPlaytestMaster;
const source = await Bun.file(resolve(folder, project.master)).arrayBuffer();
if (new Bun.CryptoHasher("sha256").update(source).digest("hex") !== binding.sha256)
	throw new Error("The master file differs from the one bound to the Studio audio asset.");
const raw = await Bun.file(join(folder, "authoring-draft.json")).json();
const draft = validated(raw, raw, project.durationUs);
const trial = {
	...makeTrial(draft, project.durationUs / 1e6), title: project.title,
	revision: digest(draft), soundId: "rbxassetid://" + binding.assetId,
	masterSeconds: project.durationUs / 1e6, approachSeconds, travelSeconds,
};
await mkdir(output, { recursive: true });
const definition = join(output, "first-dodge.project.json");
await Bun.write(definition, JSON.stringify({
	name: "FirstDodge",
	tree: {
		$path: join(import.meta.dir, "FirstDodge.client.luau"),
		Trial: { $className: "StringValue", $properties: { Value: JSON.stringify(trial) } },
	},
}));
const model = join(output, "FirstDodge.rbxmx");
await $`rojo build ${definition} -o ${model}`.cwd(join(root, "roblox"));
console.log(model);
