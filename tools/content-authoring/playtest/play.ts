import { judgeTap } from "../../../roblox/web/src/game/judgement";
import { ArenaSound } from "../../../roblox/web/src/arena/arena-sound";
import type { Lane } from "../../chart-pipeline/src/chart-format";
import { approachSeconds, travelSeconds, type Trial } from "./trial";

function element<T extends HTMLElement>(id: string) {
	const value = document.getElementById(id);
	if (!value) throw Error("Missing playtest control: " + id);
	return value as T;
}
const startButton = element<HTMLButtonElement>("start");
const moveButton = element<HTMLButtonElement>("move");
const pads = [...document.querySelectorAll<HTMLButtonElement>(".pad")];
const cue = element("cue"), cueTitle = element("cue-title"), cueDetail = element("cue-detail");
const highway = element("highway"), grade = element("grade"), score = element("score"), result = element("result");
const keys = ["KeyZ", "KeyX", "KeyC"] as const;
const sound = new ArenaSound();
let trial: Trial, music: AudioBuffer, context: AudioContext;
let source: AudioBufferSourceNode | null = null;
let scheduledAt = 0, arrivalTime = Infinity, warned = false, impacted = false;
let hits = 0, gradeUntil = 0, frame = 0;
const judged = new Set<number>(), successful = new Set<number>();
let heads: HTMLElement[] = [];
const songTime = () => trial.start + Math.max(0, context.currentTime - scheduledAt);

function message(title: string, detail: string, tone = "") {
	cueTitle.textContent = title;
	cueDetail.textContent = detail;
	cue.dataset.tone = tone;
}
function stop() {
	cancelAnimationFrame(frame);
	if (source) {
		source.onended = null;
		source.stop();
		source.disconnect();
		source = null;
	}
	for (const pad of pads) { pad.disabled = true; pad.classList.remove("lit"); }
	moveButton.disabled = true;
	startButton.disabled = false;
	startButton.textContent = "Play again";
}
function finish() {
	const safe = arrivalTime <= trial.impact;
	const impactIndex = trial.notes.findIndex(n => Math.abs(n.time - trial.impact) < 0.001);
	stop();
	for (const head of heads) head.hidden = true;
	grade.textContent = "";
	message(safe ? "Pulse dodged" : "Pulse hit", safe ? "You reached shelter in time." : "Reach shelter before impact.", safe ? "safe" : "hit");
	result.textContent = "Guitar: " + hits + " of " + trial.notes.length + " notes hit."
		+ (impactIndex >= 0 ? " Note at impact: " + (successful.has(impactIndex) ? "hit." : "missed.") : "");
}
function tap(lane: Lane) {
	if (!source) return;
	const now = songTime();
	const input = judgeTap(trial.notes, judged, now, lane);
	const i = input.noteIndex;
	if (i !== undefined && input.grade !== "miss") {
		judged.add(i);
		successful.add(i);
		hits++;
		heads[i]!.hidden = true;
		score.textContent = hits + " / " + trial.notes.length + " notes";
		sound.playEffect({ type: "perform-contact", grade: input.grade, stepId: String(i),
			contactTime: now, timing: "immediate", offsetMilliseconds: input.offsetMs ?? 0 });
	}
	grade.textContent = i === undefined ? "Off beat" : input.grade[0]!.toUpperCase() + input.grade.slice(1);
	gradeUntil = now + 0.35;
	pads[lane]!.classList.add("lit");
	setTimeout(() => pads[lane]!.classList.remove("lit"), 100);
}
function move() {
	if (!source) return;
	const now = songTime();
	if (arrivalTime !== Infinity || now < trial.warning || now >= trial.impact) return;
	arrivalTime = now + travelSeconds;
	moveButton.disabled = true;
	message("Moving to shelter", "Keep playing the guitar.", "warning");
}
function drawNotes(now: number) {
	const height = highway.clientHeight;
	for (const [i, n] of trial.notes.entries()) {
		if (judged.has(i)) continue;
		const until = n.time - now;
		const head = heads[i]!;
		if (until < -0.17) {
			judged.add(i);
			head.hidden = true;
		} else {
			head.hidden = until > approachSeconds;
			if (!head.hidden) head.style.transform = "translateY(" + (height * 0.86 * (1 - until / approachSeconds) - 4.5) + "px)";
		}
	}
}
function render() {
	if (!source) return;
	const now = songTime();
	if (now >= trial.end) { finish(); return; }
	drawNotes(now);
	if (now >= trial.warning && !warned) {
		warned = true;
		moveButton.disabled = arrivalTime !== Infinity;
		sound.playEffect({ type: "boss-prepare", eventId: "pulse", attackType: "burst" });
	}
	if (warned && !impacted) {
		if (now >= trial.impact) {
			impacted = true;
			moveButton.disabled = true;
			const safe = arrivalTime <= trial.impact;
			message(safe ? "Pulse dodged" : "Pulse hit", "Finish the guitar phrase.", safe ? "safe" : "hit");
			sound.playEffect({ type: "boss-impact", eventId: "pulse", avoided: safe, damage: 0 });
		} else if (arrivalTime <= now) {
			if (cue.dataset.tone !== "safe") message("In shelter", "Keep playing the guitar.", "safe");
		} else if (arrivalTime === Infinity) {
			message("Pulse incoming · move to shelter", (trial.impact - now).toFixed(1) + " s to impact", "warning");
		}
	}
	if (grade.textContent && now >= gradeUntil) grade.textContent = "";
	frame = requestAnimationFrame(render);
}
async function start() {
	if (source || startButton.disabled) return;
	startButton.disabled = true;
	try {
		sound.unlock();
		await context.resume();
		judged.clear(); successful.clear();
		hits = 0; warned = false; impacted = false; arrivalTime = Infinity;
		grade.textContent = result.textContent = "";
		score.textContent = "0 / " + trial.notes.length + " notes";
		message("Midline", "Play the incoming notes.");
		source = context.createBufferSource();
		source.buffer = music;
		source.connect(context.destination);
		scheduledAt = context.currentTime + 0.06;
		source.onended = finish;
		source.start(scheduledAt);
		for (const pad of pads) pad.disabled = false;
		startButton.textContent = "Playing…";
		render();
	} catch (err) {
		stop();
		result.textContent = "Playback could not start. " + String(err);
	}
}
for (const [i, pad] of pads.entries()) {
	pad.onpointerdown = e => { e.preventDefault(); tap(i as Lane); };
	pad.onclick = e => { if (e.detail === 0) tap(i as Lane); };
}
moveButton.onpointerdown = e => { e.preventDefault(); move(); };
moveButton.onclick = move;
document.addEventListener("keydown", e => {
	if (!source || e.altKey || e.ctrlKey || e.metaKey || e.repeat) return;
	const lane = keys.findIndex(k => k === e.code);
	if (lane >= 0) { e.preventDefault(); tap(lane as Lane); }
	if (e.key === "ArrowLeft") { e.preventDefault(); move(); }
});
document.addEventListener("visibilitychange", () => {
	if (document.hidden && source) {
		stop();
		for (const head of heads) head.hidden = true;
		message("Trial interrupted", "Play again when you’re ready.");
	}
});
async function load() {
	const [config, audio] = await Promise.all([fetch("/trial.json"), fetch("/music.wav")]);
	if (!config.ok || !audio.ok) throw Error("Could not load the rehearsal.");
	trial = await config.json();
	context = new AudioContext({ latencyHint: "interactive" });
	music = await context.decodeAudioData(await audio.arrayBuffer());
	heads = trial.notes.map(n => {
		const head = document.createElement("span");
		head.className = "note l" + n.lane;
		head.style.left = (n.lane * 100 / 3 + (100 / 3 - 18) / 2) + "%";
		head.hidden = true;
		highway.append(head);
		return head;
	});
	drawNotes(trial.notes[0]!.time - 0.5);
	score.textContent = "0 / " + trial.notes.length + " notes";
	startButton.textContent = "Start playtest";
	startButton.disabled = false;
	startButton.onclick = start;
}
load().catch(err => {
	startButton.textContent = "Reload playtest";
	startButton.disabled = false;
	startButton.onclick = () => location.reload();
	result.textContent = "Music could not load. " + String(err);
});
