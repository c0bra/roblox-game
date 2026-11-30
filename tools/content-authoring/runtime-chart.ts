import type { Draft } from "./draft";

const passageContributionUnits = 1_000;

export type RuntimeChartEvent = Draft["charts"][string][number] & {
	readonly passageId: string | null;
	readonly contributionUnits: number | null;
};

export type RuntimeRhythmFinding = {
	readonly kind:
		| "crossing-passage"
		| "empty-passage"
		| "outside-passage";
	readonly chartId: string;
	readonly eventId: string | null;
	readonly passageId: string | null;
	readonly atUs: number;
};

export type RuntimeRhythm = {
	readonly weighting: "equal-draft-v1";
	readonly passageMaximumContributionUnits: 1_000;
	readonly passages: Draft["passages"];
	readonly charts: Record<
		string,
		{
			readonly events: readonly RuntimeChartEvent[];
		}
	>;
	readonly findings: readonly RuntimeRhythmFinding[];
};

export const runtimeRhythm = (draft: Draft): RuntimeRhythm => {
	const findings: RuntimeRhythmFinding[] = [];
	const charts = Object.fromEntries(
		Object.entries(draft.charts).map(([chartId, notes]) => {
			const contributionByEvent = new Map<string, number>();
			for (const passage of draft.passages) {
				const members = notes.filter(
					(note) =>
						note.timeUs >= passage.startUs && note.timeUs < passage.endUs,
				);
				if (members.length === 0) {
					findings.push({
						kind: "empty-passage",
						chartId,
						eventId: null,
						passageId: passage.id,
						atUs: passage.startUs,
					});
					continue;
				}
				const minimum = Math.floor(
					passageContributionUnits / members.length,
				);
				const remainder = passageContributionUnits % members.length;
				members.forEach((note, index) => {
					contributionByEvent.set(
						note.eventId,
						minimum + (index < remainder ? 1 : 0),
					);
					if (note.timeUs + note.durationUs > passage.endUs)
						findings.push({
							kind: "crossing-passage",
							chartId,
							eventId: note.eventId,
							passageId: passage.id,
							atUs: passage.endUs,
						});
				});
			}
			const events = notes.map((note): RuntimeChartEvent => {
				const passage = draft.passages.find(
					(candidate) =>
						note.timeUs >= candidate.startUs && note.timeUs < candidate.endUs,
				);
				if (!passage)
					findings.push({
						kind: "outside-passage",
						chartId,
						eventId: note.eventId,
						passageId: null,
						atUs: note.timeUs,
					});
				return {
					...note,
					passageId: passage?.id ?? null,
					contributionUnits: contributionByEvent.get(note.eventId) ?? null,
				};
			});
			return [chartId, { events }];
		}),
	);
	return {
		weighting: "equal-draft-v1",
		passageMaximumContributionUnits: passageContributionUnits,
		passages: draft.passages,
		charts,
		findings,
	};
};
