"""Finding a recognizer by name, and what a missing MediaPipe says."""

import re
import sys
from pathlib import Path

import pytest

from solarian_hand_signs.recognizers.base import NO_GESTURE, SignRecognizer, load_recognizer
from solarian_hand_signs.recognizers.mediapipe import INSTALL_HINT, MediaPipeRecognizer


def test_mediapipe_is_found_by_name():
    assert load_recognizer("mediapipe") is MediaPipeRecognizer


def test_mediapipe_declares_the_signs_the_readme_lists():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    table = readme.split("## The signs")[1].split("`None` is a hand")[0]
    rows = [line.split("|")[1] for line in table.splitlines() if line.startswith("| `")]
    assert MediaPipeRecognizer.signs == {sign for row in rows for sign in re.findall(r"`(\w+)`", row)}
    assert len(MediaPipeRecognizer.signs) == 12 and NO_GESTURE not in MediaPipeRecognizer.signs
    # Not declared: another recognizer's signs are not checked.
    assert SignRecognizer.signs is None


def test_without_mediapipe_the_error_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "mediapipe", None)
    with pytest.raises(ImportError, match="--no-deps") as error:
        MediaPipeRecognizer({"direction_band_deg": 30})
    assert str(error.value) == INSTALL_HINT
    assert 'pip install --no-deps "mediapipe>=1.4,<2"' in INSTALL_HINT
    assert 'pip install "flatbuffers~=25.9"' in INSTALL_HINT
