"""The contract between a recognizer and the tracker."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any

import numpy as np

#: The sign of a hand with no gesture the recognizer knows. Reserved: it cannot be mapped.
NO_GESTURE = "None"

GROUP = "solarian.hand_sign_recognizers"


@dataclass(frozen=True)
class Hand:
    """One visible hand: its sign, the recognizer's score for it, and its share of the frame."""

    sign: str
    score: float
    area: float
    #: Read loosely enough that it may only stop: never a command, whatever ``commands`` maps.
    stop_only: bool = False


class SignRecognizer:
    """Reads the hands in a frame. A plugin registers its own under ``solarian.hand_sign_recognizers``."""

    #: Every sign :meth:`recognize` can give, without :data:`NO_GESTURE`. The
    #: skill refuses to start with a setting that names another, such as a
    #: mistyped stop sign. None: not declared, so nothing is checked.
    signs: frozenset[str] | None = None

    def __init__(self, cfg: dict[str, Any]):
        """``cfg`` is this recognizer's own block of hand_sign.yaml."""
        self.cfg = cfg

    def recognize(self, frame: np.ndarray, timestamp_ms: int) -> list[Hand]:
        """The hands in an RGB ``frame``; ``timestamp_ms`` is strictly increasing.

        Returns every visible hand, two at least: a hand with no known gesture
        comes back as :data:`NO_GESTURE`, because the tracker refuses a command
        while a second hand shows.
        """
        raise NotImplementedError

    def close(self) -> None:
        """Release the model."""


def load_recognizer(name: str) -> type[SignRecognizer]:
    for entry in entry_points(group=GROUP):
        if entry.name == name:
            return entry.load()
    names = sorted(entry.name for entry in entry_points(group=GROUP))
    raise ValueError(f"hand_sign: no recognizer '{name}'; installed: {', '.join(names) or 'none'}")
