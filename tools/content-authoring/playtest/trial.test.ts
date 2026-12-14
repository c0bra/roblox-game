import { expect, test } from "bun:test";
import { validated } from "../draft";
import { makeTrial } from "./trial";

test("keeps the impact note on the master clock and gives the last tap its late window", () => {
	const raw = {
		version: 1, sourceRevision: "fixture", notes: "", passages: [], beats: [],
		charts: { "guitar/Normal": [3_000_000, 10_000_000, 13_595_000, 13_610_000]
			.map(timeUs => ({ timeUs, durationUs: 0, lane: 2 })) },
		events: [{ id: "bc.encounter.pulse", name: "Pulse", kind: "fixed", source: "all",
			startUs: 10_000_000, endUs: 12_000_000, warningUs: 3_200_000, reviewed: false }],
	};
	const draft = validated(raw, raw, 20_000_000);
	const trial = makeTrial(draft, 20);
	expect(trial.warning).toBeCloseTo(6.8);
	expect(trial.notes.map(n => n.time)).toEqual([trial.impact, 13.595]);
	expect(trial.end - trial.notes[1]!.time).toBeGreaterThanOrEqual(0.17);
});
