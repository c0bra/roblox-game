import type { RawChartEvent, TimeSpan } from "./types";

const attackTolerance = 0.06;

// QM transcription reports polyphonic MIDI notes in release order. A chord
// supplies one playable attack, using its longest voice as the register.
export function guitarAccents(
  onsets: readonly number[],
  transcription: readonly (readonly number[])[],
  active: readonly TimeSpan[],
): RawChartEvent[] {
  const notes = transcription
    .flatMap(([time, duration, pitch]) =>
      time !== undefined &&
      duration !== undefined &&
      duration >= 0.08 &&
      pitch !== undefined &&
      pitch >= 33 &&
      pitch <= 96
        ? [{ time, duration, pitch }]
        : [],
    )
    .sort(
      (a, b) => a.time - b.time || b.duration - a.duration || b.pitch - a.pitch,
    );

  const accents: RawChartEvent[] = [];
  let index = 0;
  for (const [i, onset] of onsets.entries()) {
    // Split overlapping windows at their midpoint so a note start can
    // corroborate only the nearest measured pick attack.
    const end = Math.min(
      onset + attackTolerance,
      (onset + (onsets[i + 1] ?? Infinity)) / 2,
    );
    const span = active.find((s) => s.start <= onset && onset < s.end);
    let closestDistance = Infinity;
    let pitch: number | undefined;
    for (
      let note = notes[index];
      note && note.time <= end;
      note = notes[++index]
    ) {
      const distance = Math.abs(note.time - onset);
      if (
        span &&
        note.time >= span.start &&
        note.time < span.end &&
        note.time >= onset - attackTolerance &&
        distance < closestDistance
      ) {
        closestDistance = distance;
        pitch = note.pitch;
      }
    }
    if (pitch !== undefined)
      accents.push({ time: onset, pitch, duration: 0, strength: 1 });
  }
  return accents;
}
