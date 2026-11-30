import { expect, test } from "bun:test";
import { validated } from "./draft";
import { runtimeRhythm } from "./runtime-chart";

const legacy = {
	version: 1,
	sourceRevision: "fixture",
	notes: "",
	charts: {
		"guitar/Easy": [
			{ timeUs: 1, lane: 0, durationUs: 0 },
			{ timeUs: 3, lane: 1, durationUs: 0 },
		],
		"guitar/Normal": [
			{ timeUs: 1, lane: 1, durationUs: 0 },
			{ timeUs: 2, lane: 2, durationUs: 3 },
			{ timeUs: 3, lane: 0, durationUs: 0 },
		],
	},
	passages: [{ name: "Verse", startUs: 0, endUs: 4 }],
	beats: [0, 2, 4],
	meter: 4,
	rests: [],
	events: [],
} as const;

test("legacy charts gain stable derived identities and provisional lineage groups", () => {
	// Given a draft created before chart lineage was persisted.
	const first = validated(legacy, legacy, 10);

	// When the same draft is parsed again.
	const second = validated(legacy, legacy, 10);

	// Then identities are deterministic, derived IDs stay unique, and a shared
	// source-time event keeps one provisional lineage group across difficulties.
	expect(second.charts).toEqual(first.charts);
	const events = Object.values(first.charts).flat();
	expect(new Set(events.map((event) => event.eventId)).size).toBe(events.length);
	expect(first.charts["guitar/Easy"]?.[0]?.lineageId).toBe(
		first.charts["guitar/Normal"]?.[0]?.lineageId,
	);
	expect(first.charts["guitar/Easy"]?.[0]?.eventId).not.toBe(
		first.charts["guitar/Normal"]?.[0]?.eventId,
	);
});

test("each populated passage distributes exactly one thousand contribution units", () => {
	// Given different note densities for the same authored passage.
	const draft = validated(legacy, legacy, 10);

	// When the runtime rhythm projection is built.
	const projection = runtimeRhythm(draft);

	// Then every role/difficulty receives the same passage maximum.
	for (const chart of Object.values(projection.charts)) {
		expect(
			chart.events.reduce(
				(total, event) => total + (event.contributionUnits ?? 0),
				0,
			),
		).toBe(1_000);
	}
	expect(
		projection.charts["guitar/Normal"]?.events.map(
			(event) => event.contributionUnits,
		),
	).toEqual([334, 333, 333]);
});

test("uncovered and passage-crossing notes remain explicit draft findings", () => {
	// Given a hold that crosses the passage end and a note outside all passages.
	const baseline = validated(legacy, legacy, 10);
	const normal = baseline.charts["guitar/Normal"];
	if (!normal) throw new Error("Missing Normal fixture chart");
	const raw = {
		...baseline,
		charts: {
			...baseline.charts,
			"guitar/Normal": [
				...normal,
				{
					timeUs: 8,
					durationUs: 0,
					lane: 1,
					eventId: "manual.event",
					lineageId: "manual.lineage",
				},
			],
		},
	};
	const draft = validated(raw, baseline, 10);
	const crossing = draft.charts["guitar/Normal"]?.[1];
	if (!crossing) throw new Error("Missing crossing fixture event");

	// When the runtime rhythm projection is built.
	const projection = runtimeRhythm(draft);

	// Then neither incomplete passage coverage nor crossing allocation is hidden.
	expect(
		projection.findings.map(({ kind, eventId }) => [kind, eventId]),
	).toEqual([
		["crossing-passage", crossing.eventId],
		["outside-passage", "manual.event"],
	]);
	expect(
		projection.charts["guitar/Normal"]?.events.at(-1)?.contributionUnits,
	).toBeNull();
});

test("duplicate derived identities and overlapping passages are rejected", () => {
	// Given an otherwise valid migrated draft.
	const baseline = validated(legacy, legacy, 10);
	const duplicate = baseline.charts["guitar/Easy"]?.[0];
	const normal = baseline.charts["guitar/Normal"];
	if (!normal) throw new Error("Missing Normal fixture chart");

	// When invalid identity or passage data crosses the draft boundary.
	const duplicateIdentity = {
		...baseline,
		charts: {
			...baseline.charts,
			"guitar/Normal": normal.map((event, index) =>
				index === 0 && duplicate
					? { ...event, eventId: duplicate.eventId }
					: event,
			),
		},
	};
	const overlappingPassages = {
		...baseline,
		passages: [
			...baseline.passages,
			{ name: "Overlap", startUs: 3, endUs: 5 },
		],
	};

	// Then ambiguous runtime identity and contribution ownership cannot be saved.
	expect(() => validated(duplicateIdentity, baseline, 10)).toThrow(
		"Duplicate chart event identity",
	);
	expect(() => validated(overlappingPassages, baseline, 10)).toThrow(
		"Passages cannot overlap",
	);
});
