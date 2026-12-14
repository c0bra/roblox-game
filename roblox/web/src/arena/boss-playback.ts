import type { AnimationGroup } from "@babylonjs/core";
import type { ArenaRunPhase } from "./combat";
import type { ArenaAttackPresentation } from "./presentation";

const hitWindowSeconds = 0.3;
const attackClips = {
  sweep: { prepare: "No", impact: "Weapon" },
  burst: { prepare: "Jump_Idle", impact: "Punch" },
} as const;

type Clip = Pick<AnimationGroup, "name" | "isPlaying" | "start" | "stop">;

export class BossPlayback {
  private readonly hitClips: readonly [Clip, ...Clip[]];
  private nextHit = 0;
  private current: Clip | undefined;
  private lastHit: Clip | undefined;
  private contactPending = false;
  private hitUntil = -Infinity;

  constructor(private readonly clips: ReadonlyMap<string, Clip>) {
    const [first, ...rest] = [...clips.values()]
      .filter((clip) => /^HitReact_(?:0[1-9]|[1-9]\d+)$/.test(clip.name))
      .sort((a, b) => a.name.localeCompare(b.name, "en", { numeric: true }));
    this.hitClips = [first ?? this.require("HitReact"), ...rest];
  }

  intro(): void {
    for (const name of ["Wave", "Idle", "Duck", "Yes", "Death"])
      this.require(name);
    for (const attack of Object.values(attackClips)) {
      this.require(attack.prepare);
      this.require(attack.impact);
    }
    for (const clip of this.clips.values()) clip.stop();
    this.play(this.require("Wave"), false);
  }

  contact(): void {
    this.contactPending = true;
  }

  reset(): void {
    this.current?.stop();
    this.current = undefined;
    this.contactPending = false;
    this.lastHit = undefined;
    this.nextHit = 0;
    this.hitUntil = -Infinity;
  }

  update(
    phase: ArenaRunPhase,
    attack: ArenaAttackPresentation | undefined,
    time: number,
  ): void {
    const contact = this.contactPending;
    this.contactPending = false;
    if (phase === "victory" || phase === "failed-resolve") {
      this.hitUntil = -Infinity;
      this.play(this.require(phase === "victory" ? "Death" : "Yes"), false);
      return;
    }
    if (attack && attack.phase !== "recovery") {
      this.hitUntil = -Infinity;
      this.play(
        this.require(attackClips[attack.type][attack.phase]),
        attack.phase === "prepare",
      );
      return;
    }
    if (phase === "running") {
      if (contact && time >= this.hitUntil) {
        const clip = this.hitClips[this.nextHit] ?? this.hitClips[0];
        this.nextHit = (this.nextHit + 1) % this.hitClips.length;
        this.play(clip, false, true);
        this.lastHit = clip;
        this.hitUntil = time + hitWindowSeconds;
        return;
      }
      if (
        this.current &&
        this.current === this.lastHit &&
        (time < this.hitUntil || (!attack && this.current.isPlaying))
      )
        return;
    }
    this.play(this.require(attack ? "Duck" : "Idle"), !attack);
  }

  private require(name: string): Clip {
    const clip = this.clips.get(name);
    if (!clip) throw new Error(`Arena boss is missing animation ${name}`);
    return clip;
  }

  private play(clip: Clip, loop: boolean, restart = false): void {
    if (clip === this.current && !restart) return;
    this.current?.stop();
    clip.start(loop, 1, undefined, undefined, false);
    this.current = clip;
  }
}
