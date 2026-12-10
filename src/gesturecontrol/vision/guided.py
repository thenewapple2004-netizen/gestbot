"""Guided physical test: predefined trials, timed recording, the tester confirms each.

Only decisions and scores are recorded: no images and no landmarks. Frames of one
trial are strongly correlated, so trials, not frames, are the independent units.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

from gesturecontrol.vision.drawing import HAND_CONNECTIONS, draw_label
from gesturecontrol.vision.live_recognition import draw_skeleton

SPACE = 32
FRONT, BACK = "palm to camera", "BACK of hand to camera"
HOW = {
    "call": ("thumb and little finger out, others folded", FRONT),
    "dislike": ("thumb pointing down, fingers folded", ""),
    "fist": ("closed fist", FRONT),
    "four": ("four fingers up, thumb folded", FRONT),
    "like": ("thumb pointing up, fingers folded", ""),
    "mute": ("index finger up against your lips", ""),
    "ok": ("thumb and index make a ring, other three up", FRONT),
    "one": ("index finger up", FRONT),
    "palm": ("open hand, all fingers up and spread", FRONT),
    "peace": ("index and middle up, APART (V)", FRONT),
    "peace_inverted": ("index and middle up, APART (V)", BACK),
    "rock": ("index and little finger up", FRONT),
    "stop": ("open hand, fingers up and TOGETHER", FRONT),
    "stop_inverted": ("open hand, fingers up and together", BACK),
    "three": ("index, middle and ring up", FRONT),
    "three2": ("thumb, index and middle out", FRONT),
    "two_up": ("index and middle up, TOGETHER", FRONT),
    "two_up_inverted": ("index and middle up, TOGETHER", BACK),
}


@dataclass(frozen=True)
class Trial:
    kind: str  # gesture, quiet, no_hand, two, transition, observe
    title: str
    instruction: str
    expected: tuple[str, ...] = ()
    hand: str | None = None  # "Right" or "Left" when one particular hand is asked for


def build_plan(hands: tuple[str, ...] = ("Right", "Left"), only: list[str] | None = None
               ) -> list[Trial]:
    plan = []
    for label, (shape, facing) in HOW.items():
        for side in hands:
            plan.append(Trial("gesture", f"{label} - {side.upper()} hand",
                              ", ".join(x for x in (shape, facing) if x), (label,), side))
    if only:
        return [t for t in plan if t.expected[0] in only]
    for side in hands:
        plan.append(Trial("quiet", f"no_gesture - relaxed {side} hand",
                          "let the hand hang relaxed, no sign", (), side))
    plan += [Trial("no_hand", f"no hand {n}", "keep both hands out of view") for n in (1, 2)]
    plan += [Trial("quiet", f"ordinary: {name}", text) for name, text in (
        ("waving", "move an open, relaxed hand around loosely"),
        ("face", "touch your face or scratch your head"),
        ("object", "hold a pen or phone and move it"))]
    plan += [Trial("two", f"two hands: {a} + {b}", f"one hand {a}, the other {b}", (a, b))
             for a, b in (("fist", "palm"), ("like", "like"), ("peace", "ok"))]
    plan += [Trial("transition", f"change: {a} to {b}", f"start with {a}, change to {b} halfway",
                   (a, b)) for a, b in (("fist", "palm"), ("one", "peace"), ("two_up", "peace"))]
    plan += [Trial("observe", f"unclear: {name}", text) for name, text in (
        ("half closed", "hold the fingers half curled"),
        ("edge on", "turn the hand sideways, edge toward the camera"))]
    return plan


def frame_outcome(trial: Trial, hands: list) -> str:
    """hands: Recognition results, largest hand first."""
    commands = [h for h in hands if h.status == "gesture"]
    if trial.kind == "no_hand":
        return "correct" if not hands else ("false_command" if commands else "hand_seen")
    if not hands:
        return "missed"
    if trial.kind == "quiet":
        return "false_command" if commands else "quiet"
    if trial.kind == "two":
        if len(hands) < 2:
            return "missed"
        pair = hands[:2]
        if any(h.status == "invalid" for h in pair):
            return "invalid"
        if any(h.status == "uncertain" for h in pair):
            return "rejected"
        return "correct" if sorted(h.label for h in pair) == sorted(trial.expected) \
            else "incorrect"
    first = hands[0]
    if first.status == "invalid":
        return "invalid"
    if first.status == "uncertain":
        return "rejected"
    if trial.kind == "gesture":
        return "correct" if first.label == trial.expected[0] else "incorrect"
    if first.status == "no_gesture":
        return "quiet"
    if trial.kind == "transition":
        return "correct" if first.label in trial.expected else "false_command"
    return "command"


def score_trial(trial: Trial, frames: list[list]) -> dict:
    outcomes = Counter(frame_outcome(trial, hands) for hands in frames)
    total = len(frames)
    if not total:
        verdict = "no_frames"
    elif trial.kind == "quiet":
        verdict = "false_command" if outcomes["false_command"] else "passed"
    elif trial.kind in ("gesture", "two", "no_hand"):
        verdict = "correct" if outcomes["correct"] > total / 2 else \
            Counter({k: v for k, v in outcomes.items() if k != "correct"}).most_common(1)[0][0]
    else:
        verdict = "observed"
    first = [hands[0] for hands in frames if len(hands) == 1]
    flips = changes_on_flip = changes_other = 0
    for before, after in zip(first, first[1:]):
        flipped = before.handedness != after.handedness
        flips += flipped
        if before.label != after.label:
            changes_on_flip += flipped
            changes_other += not flipped
    sides = Counter(h.handedness for h in first)
    sequence = []
    for hands in frames:
        value = "+".join("none" if h.label is None else
                         (h.label if h.status != "uncertain" else "uncertain") for h in hands) \
            or "no hand"
        if sequence and sequence[-1][0] == value:
            sequence[-1][1] += 1
        else:
            sequence.append([value, 1])
    return {
        "kind": trial.kind, "title": trial.title, "expected": list(trial.expected),
        "requested_hand": trial.hand, "frames": total, "verdict": verdict,
        "outcomes": dict(outcomes), "sequence": sequence,
        "handedness": {
            "single_hand_frames": len(first), "predicted": dict(sides), "flips": flips,
            "label_changes_on_flip_frames": changes_on_flip,
            "label_changes_on_other_frames": changes_other,
            "lowest_score": min((h.handedness_score for h in first), default=None),
            "frames_matching_requested_hand": sides.get(trial.hand, 0) if trial.hand else None,
        },
    }


def summarize_trials(results: list[dict]) -> dict:
    """Only confirmed trials count. Trial-level and frame-level are kept apart."""
    used = [r for r in results if r["confirmed"] == "yes"]
    by_kind, frames = {}, {}
    for result in used:
        by_kind.setdefault(result["kind"], Counter())[result["verdict"]] += 1
        frames.setdefault(result["kind"], Counter()).update(result["outcomes"])
    asked = [r for r in used if r["requested_hand"] and r["handedness"]["single_hand_frames"]]
    pairs = sum(max(r["handedness"]["single_hand_frames"] - 1, 0) for r in used)
    return {
        "trials_recorded": len(results), "trials_confirmed": len(used),
        "excluded_not_confirmed": sum(r["confirmed"] == "no" for r in results),
        "redone": sum(r["confirmed"] == "redone" for r in results),
        "trial_level": {k: dict(v) for k, v in by_kind.items()},
        "frame_level_correlated": {k: dict(v) for k, v in frames.items()},
        "handedness": {
            "frame_pairs": pairs,
            "flips": sum(r["handedness"]["flips"] for r in used),
            "label_changes_on_flip_frames": sum(
                r["handedness"]["label_changes_on_flip_frames"] for r in used),
            "label_changes_on_other_frames": sum(
                r["handedness"]["label_changes_on_other_frames"] for r in used),
            "requested_hand_frames": sum(r["handedness"]["single_hand_frames"] for r in asked),
            "frames_matching_requested_hand": sum(
                r["handedness"]["frames_matching_requested_hand"] for r in asked),
        },
    }


class GuidedSession:
    """ready -(space)-> countdown -> recording -> confirm -(y/n/r)-> next trial."""

    def __init__(self, plan: list[Trial], references: dict, countdown: float, duration: float,
                 save, mirror: bool = True, clock=time.monotonic):
        self.plan, self.references, self.mirror = plan, references, mirror
        self.countdown, self.duration, self._save, self._clock = countdown, duration, save, clock
        self.index, self.state, self.results = 0, "ready", []
        self._frames: list = []
        self._since = 0.0
        self._score: dict | None = None

    @property
    def trial(self) -> Trial | None:
        return self.plan[self.index] if self.index < len(self.plan) else None

    @property
    def hides_predictions(self) -> bool:
        """So the tester cannot adjust the pose until the answer looks right."""
        return self.state in ("countdown", "recording")

    def _advance(self) -> None:
        self.index += 1
        self.state = "ready" if self.trial else "done"

    def observe(self, hands: list) -> None:
        now = self._clock()
        if self.state == "countdown" and now - self._since >= self.countdown:
            self.state, self._since, self._frames = "recording", now, []
        if self.state == "recording":
            if now - self._since < self.duration:
                self._frames.append(list(hands))
            else:
                self._score = score_trial(self.trial, self._frames)
                self.state = "confirm"

    def key(self, code: int) -> None:
        letter = chr(code).lower() if 0 <= code < 128 else ""
        if self.state == "ready" and code == SPACE:
            self.state, self._since = "countdown", self._clock()
        elif self.state == "ready" and letter == "s":
            self._advance()
        elif self.state == "confirm" and letter in ("y", "n", "r"):
            confirmed = {"y": "yes", "n": "no", "r": "redone"}[letter]
            self.results.append({**self._score, "confirmed": confirmed})
            self._save(self.results)
            if letter == "r":
                self.state = "ready"
            else:
                self._advance()

    def lines(self) -> list[str]:
        if self.state == "done":
            return ["All trials done. Press Q."]
        head = f"Trial {self.index + 1}/{len(self.plan)}: {self.trial.title}"
        if self.state == "ready":
            return [head, self.trial.instruction, "SPACE start   S skip"]
        if self.state == "countdown":
            left = self.countdown - (self._clock() - self._since)
            return [head, self.trial.instruction, f"get ready... {max(left, 0):.0f}"]
        if self.state == "recording":
            return [head, self.trial.instruction, "RECORDING - hold it"]
        return [head, f"result: {self._score['verdict']} {self._score['outcomes']}",
                "Did you do it as asked?  Y yes   N no/unsure   R redo"]

    def draw(self, display) -> None:
        height, width = display.shape[:2]
        for number, text in enumerate(self.lines()):
            draw_label(display, text, (10, height - 58 + 22 * number), (0, 255, 255))
        trial = self.trial
        if trial is None or trial.kind not in ("gesture", "two", "transition"):
            return
        side = trial.hand or "Right"
        shown = trial.expected if trial.kind != "gesture" else trial.expected[:1]
        for position, label in enumerate(shown):
            pose = self.references.get((label, side))
            if pose is not None:
                draw_skeleton(display, pose, (width - 175 * (len(shown) - position) - 5, 90), 170,
                              HAND_CONNECTIONS, f"{label} ({side})", self.mirror)
