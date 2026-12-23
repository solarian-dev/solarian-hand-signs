"""From the hands in each frame to reports: a stop, a sign being held, a command.

The stop sign counts at once, with lax filters. Any other sign in ``commands``
counts only from one hand, large enough and sure enough, held for ``hold_s``;
``seen_s`` into it the tracker reports that it saw it, so a person knows to
keep holding. A frame that misses the sign, or reads another one, is forgiven
for ``grace_s``. After a command the hand has to come down (no detected hand
for ``release_s``), and the next sign counts ``cooldown_s`` later;
:meth:`SignTracker.require_release` asks for the same without a command.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from solarian_hand_signs.recognizers.base import NO_GESTURE, Hand


def finite(key: str, value: Any) -> float:
    """``value`` as a float; raises ValueError naming the setting ``key`` unless it is a finite number."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f"hand_sign: {key} is a finite number; got {value!r}")
    return number


def _score(key: str, value: Any) -> float:
    score = finite(key, value)
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"hand_sign: {key} is between 0 and 1; got {value!r}")
    return score


def _at_least_0(key: str, value: Any) -> float:
    number = finite(key, value)
    if number < 0:
        raise ValueError(f"hand_sign: {key} is 0 or more; got {value!r}")
    return number


def check_commands(commands: Mapping[str, Any], stop_sign: str) -> dict[str, dict[str, Any]]:
    """``commands`` with each sign mapped to ``{"skill": str, "params": dict}``; raises ValueError otherwise.

    ``skill`` is the name of a controller tool. Neither ``stop_sign`` nor
    :data:`NO_GESTURE` can be mapped: any unclear hand would give the command.
    """
    if not isinstance(commands, Mapping):
        raise ValueError(f"hand_sign: commands maps each sign to a skill and its params; got {commands!r}")
    checked = {}
    for sign, command in commands.items():
        if not isinstance(sign, str) or not sign:
            raise ValueError(f"hand_sign: a sign is a non-empty string; got {sign!r}")
        if sign == NO_GESTURE:
            raise ValueError(f"hand_sign: {sign!r} is a hand with no known gesture, it cannot be mapped")
        if sign == stop_sign:
            raise ValueError(f"hand_sign: {sign} is the stop sign, it cannot be mapped")
        if not isinstance(command, Mapping):
            raise ValueError(f"hand_sign: {sign} needs a mapping with skill and params; got {command!r}")
        # A mistyped "params" would start the tool without them.
        if unknown := set(command) - {"skill", "params"}:
            raise ValueError(f"hand_sign: {sign} takes only skill and params; got {sorted(map(str, unknown))}")
        skill = command.get("skill")
        if not isinstance(skill, str) or not skill:
            raise ValueError(f"hand_sign: {sign} needs a skill, the name of a controller tool; got {skill!r}")
        params = command.get("params")
        if params is None:
            params = {}
        if not isinstance(params, Mapping):
            raise ValueError(f"hand_sign: the params of {sign} are a mapping; got {params!r}")
        if "name" in params:
            raise ValueError(f"hand_sign: {sign} cannot have a param called 'name': the controller starts the tool "
                             "with start_tool(name, **params), where it is the tool's own name")
        checked[sign] = {"skill": skill, "params": deepcopy(dict(params))}
    return checked


class SignTracker:
    """Which reports a run of frames makes; no camera, no model, so it can be tested alone.

    ``update`` takes the hands of one frame and returns the reports it makes,
    each a dict with ``kind`` (``stop``, ``seen`` or ``command``) and ``sign``,
    plus the ``skill`` and ``params`` the sign maps to for the last two.
    """

    def __init__(self, cfg: dict[str, Any]):
        self.stop_sign: str = cfg.get("stop_sign")
        if not isinstance(self.stop_sign, str) or self.stop_sign in ("", NO_GESTURE):
            raise ValueError(f"hand_sign: stop_sign is mandatory and cannot be {NO_GESTURE!r}; got {self.stop_sign!r}")
        self.commands = check_commands(cfg.get("commands"), self.stop_sign)
        self.hold_s = _at_least_0("hold_s", cfg["hold_s"])
        self.seen_s = _at_least_0("seen_s", cfg["seen_s"])
        self.grace_s = _at_least_0("grace_s", cfg["grace_s"])
        self.release_s = _at_least_0("release_s", cfg["release_s"])
        self.cooldown_s = _at_least_0("cooldown_s", cfg["cooldown_s"])
        self.min_score = _score("min_score", cfg["min_score"])
        self.min_area = _score("min_area", cfg["min_area"])
        palm = cfg["palm"]
        # 0 would stop with no hand in sight.
        if finite("palm.frames", palm["frames"]) < 1:
            raise ValueError(f"hand_sign: palm.frames is at least 1; got {palm['frames']!r}")
        self.palm_frames = int(palm["frames"])
        self.palm_min_score = _score("palm.min_score", palm["min_score"])
        self.palm_repeat_s = _at_least_0("palm.repeat_s", palm["repeat_s"])
        #: Frames in a row with the stop sign, and when the last stop went out.
        self._palm_run = 0
        self._palm_stopped_at: float | None = None
        #: The command sign being held, since when, when last seen, whether reported seen.
        self._sign: str | None = None
        self._previous_frame: float | None = None
        self._since = 0.0
        self._last_seen = 0.0
        self._seen_sent = False
        self._cooldown_until = -float("inf")
        #: After a command or require_release(), no sign counts until the hands come down: one held fist is one command.
        self._await_release = False
        self._empty_since: float | None = None

    def require_release(self) -> None:
        """Count no command until the hands have been down for ``release_s``, as after one; the stop sign still counts.

        For a tracker that takes over from another: a sign still up may
        already have given its command.
        """
        self._sign = None
        self._await_release = True
        self._empty_since = None

    def blind_frame(self, now: float) -> None:
        """Take a frame too dark to show a hand, instead of ``update``: no proof that the hands came down.

        They have to be down for ``release_s`` after it. For the rest it is a
        frame with no sign: it ends a run of stop signs, and a sign being held
        is forgiven for ``grace_s``.
        """
        self._empty_since = None
        self._palm_run = 0
        self._palm_stopped_at = None
        if now - self._last_seen > self.grace_s:
            self._sign = None

    @property
    def stop_held(self) -> bool:
        """Whether the last frame was one of a held stop sign, also between the rate-limited ``stop`` reports."""
        return self._palm_run >= self.palm_frames

    def progress(self, hands: list[Hand], now: float) -> str:
        """Describe the current frame after update(), without advancing the tracker."""
        if self.stop_held:
            return "Stop sign - STOP"
        if self._await_release:
            return "Lower hand"
        if now < self._cooldown_until:
            return f"Wait {self._cooldown_until - now:.1f}s"
        if not hands:
            return "No hand"
        if len(hands) != 1:
            return "Show one hand"
        hand = hands[0]
        if hand.area < self.min_area:
            return "Move closer"
        if hand.sign not in self.commands or hand.stop_only:
            return "Unclear sign"
        if hand.score < self.min_score:
            return f"{hand.sign} (weak)"
        if self._sign != hand.sign:
            return "Changing sign"
        return f"{hand.sign} {now - self._since:.1f}/{self.hold_s:g}s"

    def update(self, hands: list[Hand], now: float) -> list[dict[str, Any]]:
        reports = []
        # Silence from the camera counts as neither a held command nor
        # a released hand. A returned frame starts a new observation.
        if self._previous_frame is not None and now - self._previous_frame > self.grace_s:
            self._sign = None
            self._empty_since = None
        self._previous_frame = now
        if hands:
            self._empty_since = None
        if any(h.sign == self.stop_sign and h.score >= self.palm_min_score for h in hands):
            self._palm_run += 1
        else:
            self._palm_run = 0
            self._palm_stopped_at = None
        if self.stop_held:
            # The stop sign cuts whatever sign was being held, and keeps the robot stopped while it stays up.
            self._sign = None
            self._await_release = True
            # (A hair under repeat_s, so frames at exactly that spacing are not a frame late.)
            if self._palm_stopped_at is None or now - self._palm_stopped_at >= self.palm_repeat_s - 1e-6:
                self._palm_stopped_at = now
                reports.append({"kind": "stop", "sign": self.stop_sign})
            return reports

        sign = None
        if len(hands) == 1:
            hand = hands[0]
            sure = hand.score >= self.min_score and hand.area >= self.min_area and not hand.stop_only
            if sure and hand.sign in self.commands:
                sign = hand.sign
        if self._await_release:
            # An unclassified hand is still a hand up: only a continuous run of
            # hand-free frames re-arms, or one held thumb would command twice.
            if not hands:
                if self._empty_since is None:
                    self._empty_since = now
                if now - self._empty_since >= self.release_s:
                    self._await_release = False
            return reports
        if now < self._cooldown_until:
            return reports
        if sign is not None and sign == self._sign:
            self._last_seen = now
        elif self._sign is not None and now - self._last_seen > self.grace_s:
            self._sign = None
        if self._sign is None and sign is not None:
            self._sign, self._since, self._last_seen, self._seen_sent = sign, now, now, False
        # A command goes out only on a frame that shows its sign.
        if self._sign is None or sign != self._sign:
            return reports
        held = now - self._since
        kind = None
        if held >= self.hold_s:
            kind = "command"
            self._sign = None
            self._cooldown_until = now + self.cooldown_s
            self._await_release = True
        elif held >= self.seen_s and not self._seen_sent:
            kind = "seen"
            self._seen_sent = True
        if kind is not None:
            reports.append({"kind": kind, "sign": sign, **deepcopy(self.commands[sign])})
        return reports
