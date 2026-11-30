import { describe, expect, test } from "bun:test";
import { compileDifficulties } from "../src/chart-compiler";
import { analyzeSong } from "../src/sonic-analysis";

describe("Sonic Annotator output", () => {
  test("ignores the blank row after a trailing newline", async () => {
    const analysis = await analyzeSong(
      {
        drums: "drums.wav",
        vocals: "vocals.wav",
        guitar: "guitar.wav",
        bass: "bass.wav",
      },
      {
        text: async (command) =>
          command.includes("vamp:beatroot-vamp:beatroot:beats")
            ? "3.12\n3.56\n"
            : "1,0.5,440\n",
        bytes: async () => new ArrayBuffer(0),
      },
    );

    expect(analysis.beatTimes).toEqual([3.12, 3.56]);
    expect(analysis.vocals).toHaveLength(1);
  });
});

test("a low-register detection uses the stem clock and original pitch, with silence excluded", async () => {
  const samples = new Float32Array(8000 * 4);
  samples.fill(0.2, 8000, 16000);
  const result = await analyzeSong(
    { drums: "d", guitar: "g", vocals: "v", bass: "b" },
    {
      text: async (cmd) =>
        cmd.includes("vamp:pyin:pyin:notes") &&
        cmd.at(-1)?.endsWith("octave.wav")
          ? "0.5,0.3,80\n1.5,0.2,80\n"
          : "",
      bytes: async () => samples.buffer,
    },
  );
  expect(result.bassRecovery?.events).toHaveLength(1);
  expect(result.bassRecovery?.events[0]).toMatchObject({
    time: 1,
    duration: 0.6,
  });
  expect(result.bassRecovery?.events[0]?.pitch).toBeCloseTo(
    69 + 12 * Math.log2(40 / 440),
    6,
  );
});

test("locally balanced guitar detection adds a quiet strum and keeps the original attack when both hear it", async () => {
  const pcm = Float32Array.from(
    { length: 16000 },
    (_, i) => 0.12 * Math.sin((2 * Math.PI * 220 * i) / 8000),
  );
  const result = await analyzeSong(
    { drums: "d", vocals: "v", guitar: "g", bass: "b" },
    {
      text: async (cmd) =>
        cmd.includes("vamp:qm-vamp-plugins:qm-onsetdetector:onsets")
          ? cmd.at(-1) === "g"
            ? "0.25\n"
            : "0.23\n1.1\n"
          : "",
      bytes: async () => pcm.buffer,
    },
  );
  expect(result.recovery.guitar.events.map((e) => e.time)).toEqual([0.25, 1.1]);
});

test("Hard guitar uses polyphonic note starts to confirm strums with ambiguous waveform pitch", async () => {
  // Active broadband sound in the first two seconds, then silence.
  let seed = 42;
  const pcm = Float32Array.from({ length: 24000 }, (_, i) => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return i < 16000 ? (seed / 2 ** 32 - 0.5) * 0.2 : 0;
  });
  const result = await analyzeSong(
    { drums: "d", guitar: "g", vocals: "v", bass: "b" },
    {
      text: async (cmd) => {
        if (cmd.at(-1) !== "g") return "";
        if (cmd.includes("vamp:qm-vamp-plugins:qm-onsetdetector:onsets"))
          return "0.1\n0.2\n0.5\n0.75\n1\n1.25\n2.25\n";
        if (cmd.includes("vamp:qm-vamp-plugins:qm-transcription:transcription"))
          // The transcriber emits MIDI, sometimes out of order as voices end.
          return "0.51,0.1,67\n0.16,0.2,54\n0.51,0.4,64\n1.26,0.02,65\n1.5,0.2,72\n2.25,0.1,69\n";
        return "";
      },
      bytes: async () => pcm.buffer,
    },
  );
  const recovery = result.recovery.guitar;
  expect(recovery.events).toEqual([]);
  expect(
    recovery.hardAccents?.map((e) => [e.time, e.pitch, e.duration]),
  ).toEqual([
    [0.2, 54, 0],
    [0.5, 64, 0],
  ]);
  const { charts } = compileDifficulties({
    instrument: "guitar",
    beatTimes: [0, 0.4, 0.8, 1.2, 1.6, 2, 2.4, 2.8],
    events: [],
    recovery,
    clip: { start: 0, duration: 3 },
    maxSnapSeconds: 0.08,
  });
  expect(charts.easy.notes).toEqual([]);
  expect(charts.medium.notes).toEqual([]);
  expect(charts.hard.notes.map((n) => n.time)).toEqual([0.2, 0.5]);
});

test("Hard recovers a side-channel pick masked in the mono mix and counts a shared pick once", async () => {
  const sidePcm = new Float32Array(8000);
  for (const start of [0.2, 0.42])
    for (let i = 0; i < 1000; i++)
      sidePcm[Math.round(start * 8000) + i] =
        0.2 * Math.sin((2 * Math.PI * i * 330) / 8000);
  const mono = new Float32Array(8000).fill(0.1);
  const result = await analyzeSong(
    { drums: "d", guitar: "g", vocals: "v", bass: "b" },
    {
      text: async (cmd) => {
        const file = cmd.at(-1);
        if (cmd.includes("vamp:qm-vamp-plugins:qm-onsetdetector:onsets")) {
          if (file === "g") return "0.18\n";
          if (file?.endsWith("side.wav")) return "0.2\n0.42\n0.85\n";
        }
        if (
          file === "g" &&
          cmd.includes("vamp:qm-vamp-plugins:qm-transcription:transcription")
        )
          return "0.18,0.12,55\n";
        return "";
      },
      bytes: async (cmd) =>
        cmd.some((v) => v.endsWith("side.wav")) ? sidePcm.buffer : mono.buffer,
    },
  );
  const recovery = result.recovery.guitar;
  expect(recovery.hardAccents?.map((n) => n.time)).toEqual([0.18, 0.42]);
  expect(recovery.events).toEqual([]);
  const { charts } = compileDifficulties({
    instrument: "guitar",
    clip: { start: 0, duration: 1 },
    beatTimes: [0, 0.4, 0.8, 1],
    maxSnapSeconds: 0.08,
    events: [],
    recovery,
  });
  expect(charts.hard.notes.map((n) => n.time)).toEqual([0.2, 0.4]);
  expect(charts.medium.notes).toEqual([]);
});
