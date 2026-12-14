import { expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readPassageProposals } from "./passage-proposals";

test("offers only proposals for this recording and rejects ambiguous boundaries", async () => {
	const folder = await mkdtemp(join(tmpdir(), "passage-proposals-"));
	const path = join(folder, "passage-proposals.json");
	const proposal = { id: "opening", name: "Opening", reason: "Bass enters", startUs: 0, endUs: 20 };
	try {
		expect(await readPassageProposals(folder, "mix", 20)).toEqual([]);
		await Bun.write(path, JSON.stringify({ sourceRevision: "mix", proposals: [proposal] }));
		expect(await readPassageProposals(folder, "mix", 20)).toEqual([proposal]);
		expect(await readPassageProposals(folder, "another-mix", 20)).toEqual([]);
		await expect(readPassageProposals(folder, "mix", 19)).rejects.toThrow("out-of-range");
		await Bun.write(path, JSON.stringify({ sourceRevision: "mix", proposals: [proposal, proposal] }));
		await expect(readPassageProposals(folder, "mix", 20)).rejects.toThrow("Duplicate");
	} finally {
		await rm(folder, { recursive: true, force: true });
	}
});
