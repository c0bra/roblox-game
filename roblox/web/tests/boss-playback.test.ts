import { afterEach, expect, test } from "bun:test";
import { Animation, AnimationGroup, NullEngine, Scene } from "@babylonjs/core";
import { BossPlayback } from "../src/arena/boss-playback";
import type { ArenaAttackPresentation } from "../src/arena/presentation";

let engine: NullEngine | undefined;
afterEach(() => engine?.dispose());

function harness(hitNames = ["HitReact_01", "HitReact_02"]) {
  engine = new NullEngine();
  const scene = new Scene(engine);
  const clips = new Map<string, AnimationGroup>();
  const starts: string[] = [];
  const names = [
    "Wave",
    "Idle",
    "Duck",
    "Yes",
    "Death",
    "No",
    "Weapon",
    "Jump_Idle",
    "Punch",
    ...hitNames,
  ];
  for (const name of names) {
    const group = new AnimationGroup(name, scene);
    const track = new Animation(
      name,
      "offset",
      24,
      Animation.ANIMATIONTYPE_FLOAT,
    );
    track.setKeys([
      { frame: 0, value: 0 },
      { frame: 24, value: 1 },
    ]);
    group.addTargetedAnimation(track, { offset: 0 });
    group.onAnimationGroupPlayObservable.add(() => starts.push(name));
    clips.set(name, group);
  }
  return { player: new BossPlayback(clips), starts, clips };
}

function attack(
  phase: ArenaAttackPresentation["phase"],
): ArenaAttackPresentation {
  return {
    eventId: "sweep",
    type: "sweep",
    phase,
    progress: 0,
    affectedPositionIds: [],
    safePositionIds: [],
  };
}

test("ordinary hits hold through updates, alternate, and finish naturally during idle", () => {
  const { player, starts, clips } = harness();
  const hit = (time: number) => {
    player.contact();
    player.update("running", undefined, time);
  };
  hit(1);
  player.update("running", undefined, 1.02);
  hit(1.12);
  player.update("running", undefined, 1.33);
  expect(starts).toEqual(["HitReact_01"]);
  hit(1.4);
  expect(clips.get("HitReact_01")?.isPlaying).toBe(false);
  clips.get("HitReact_02")?.stop();
  player.update("running", undefined, 2.2);
  hit(2.3);
  expect(starts).toEqual(["HitReact_01", "HitReact_02", "Idle", "HitReact_01"]);
});

test("telegraph, impact, and defeat override contact, without consuming a variant or replaying the cue", () => {
  const { player, starts } = harness();
  player.contact();
  player.update("running", undefined, 1);
  player.update("running", attack("prepare"), 1.05);
  player.contact();
  player.update("running", attack("prepare"), 1.06);
  player.contact();
  player.update("running", attack("impact"), 1.2);
  player.update("running", attack("recovery"), 1.4);
  player.contact();
  player.update("running", attack("recovery"), 1.5);
  player.update("running", attack("recovery"), 1.7);
  player.update("running", attack("recovery"), 1.81);
  player.contact();
  player.update("running", undefined, 2);
  player.contact();
  player.update("victory", attack("prepare"), 2.01);
  player.update("victory", undefined, 2.02);
  expect(starts).toEqual([
    "HitReact_01",
    "No",
    "Weapon",
    "Duck",
    "HitReact_02",
    "Duck",
    "HitReact_01",
    "Death",
  ]);
});

test("a single-clip boss can retrigger, and replay clears its pending contact and cooldown", () => {
  const { player, starts } = harness(["HitReact"]);
  for (const time of [20, 20.4]) {
    player.contact();
    player.update("running", undefined, time);
  }
  player.contact();
  player.reset();
  player.update("running", undefined, 0);
  player.contact();
  player.update("running", undefined, 0.05);
  expect(starts).toEqual(["HitReact", "HitReact", "Idle", "HitReact"]);
});

test("numbered ordinary hits cycle in numeric order and replay starts at the first take", () => {
  const { player, starts } = harness([
    "HitReact_100",
    "HitReact_03",
    "HitReact",
    "HitReact_Front_01",
    "HitReact_1",
    "HitReact_00",
    "HitReact_01",
    "HitReact_10",
  ]);
  for (const time of [1, 2, 3, 4, 5]) {
    player.contact();
    player.update("running", undefined, time);
  }
  player.reset();
  player.contact();
  player.update("running", undefined, 0);
  expect(starts).toEqual([
    "HitReact_01",
    "HitReact_03",
    "HitReact_10",
    "HitReact_100",
    "HitReact_01",
    "HitReact_01",
  ]);
});

test("one numbered hit can replay without a legacy clip", () => {
  const { player, starts } = harness(["HitReact_01"]);
  for (const time of [1, 2]) {
    player.contact();
    player.update("running", undefined, time);
  }
  expect(starts).toEqual(["HitReact_01", "HitReact_01"]);
});
