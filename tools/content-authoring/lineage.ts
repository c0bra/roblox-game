export type UnlinkedChartNote = {
	readonly timeUs: number;
	readonly durationUs: number;
	readonly lane: number;
	readonly eventId?: string | undefined;
	readonly lineageId?: string | undefined;
};

export type ChartNote = UnlinkedChartNote & {
	readonly eventId: string;
	readonly lineageId: string;
};

const chartParts = (chartId: string): readonly [string, string] => {
	const separator = chartId.lastIndexOf("/");
	return separator < 1
		? [chartId, "chart"]
		: [chartId.slice(0, separator), chartId.slice(separator + 1)];
};

export const withChartLineage = (
	charts: Readonly<Record<string, readonly UnlinkedChartNote[]>>,
): Record<string, ChartNote[]> =>
	Object.fromEntries(
		Object.entries(charts).map(([chartId, notes]) => {
			const [source, difficulty] = chartParts(chartId);
			const ordinalByTime = new Map<number, number>();
			return [
				chartId,
				notes.map((note) => {
					const ordinal = ordinalByTime.get(note.timeUs) ?? 0;
					ordinalByTime.set(note.timeUs, ordinal + 1);
					return {
						...note,
						lineageId:
							note.lineageId ??
							`lineage:${source}:${note.timeUs}:${ordinal}`,
						eventId:
							note.eventId ??
							`chart:${source}:${difficulty}:${note.timeUs}:${note.lane}:${ordinal}`,
					};
				}),
			];
		}),
	);

export const passageIdentity = (passage: {
	readonly name: string;
	readonly startUs: number;
	readonly endUs: number;
}): string =>
	`passage:${passage.startUs}:${passage.endUs}:${encodeURIComponent(passage.name)}`;
