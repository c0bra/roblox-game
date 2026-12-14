import type { ChartNote } from "../../chart-pipeline/src/chart-format";
import type { Draft } from "../draft";

export const travelSeconds = 0.8;
export const approachSeconds = 1.6;
export function makeTrial(draft: Draft, duration: number) {
	const cue = draft.events.find(e => e.id === "bc.encounter.pulse");
	const chart = draft.charts["guitar/Normal"];
	if (!cue || !chart) throw Error("The saved first dodge and Normal guitar chart are required.");
	const impact = cue.startUs / 1e6;
	const warning = impact - cue.warningUs / 1e6;
	const scoreFrom = Math.max(0, warning - 3.2);
	const start = Math.max(0, scoreFrom - approachSeconds);
	const normalLateWindow = 0.17;
	const scoreUntil = Math.min(duration - normalLateWindow, cue.endUs / 1e6 + approachSeconds);
	const end = scoreUntil + normalLateWindow;
	const notes = chart.filter(n => n.timeUs >= Math.round(scoreFrom * 1e6) && n.timeUs < Math.round(scoreUntil * 1e6))
		.map((n): ChartNote => {
			if (n.lane !== 0 && n.lane !== 1 && n.lane !== 2) throw Error("Unknown guitar lane.");
			return { time: n.timeUs / 1e6, duration: n.durationUs / 1e6, lane: n.lane };
		});
	if (!notes.length || notes.some(n => n.duration > 0))
		throw Error("This first-dodge rehearsal requires a playable tap-only excerpt.");
	return { start, end, warning, impact, notes };
}

export type Trial = ReturnType<typeof makeTrial> & { title: string; revision: string };
