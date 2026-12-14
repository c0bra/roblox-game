import { join } from "node:path";
import { z } from "zod";

const range = z.object({
	name: z.string().trim().min(1).max(100),
	startUs: z.int().nonnegative(),
	endUs: z.int().positive(),
});
const proposal = range.extend({
	id: z.string().min(1).max(100),
	reason: z.string().min(1),
	replaces: range.optional(),
});
const fileSchema = z.object({
	sourceRevision: z.string(),
	proposals: z.array(proposal),
});

export async function readPassageProposals(folder: string, revision: string, durationUs: number) {
	const file = Bun.file(join(folder, "passage-proposals.json"));
	if (!(await file.exists())) return [];
	const data = fileSchema.parse(await file.json());
	if (data.sourceRevision !== revision) return [];
	const ids = new Set<string>();
	for (const p of data.proposals) {
		if (ids.has(p.id) || p.startUs >= p.endUs || p.endUs > durationUs)
			throw Error("Duplicate or out-of-range passage proposal: " + p.id);
		ids.add(p.id);
	}
	return data.proposals;
}
