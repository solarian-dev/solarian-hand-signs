import ast
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path

import pytest

import solarian_hand_signs
from solarian_hand_signs.action import HandSignAction
from solarian_hand_signs.event import HandSignEvent
from solarian_hand_signs.recognizers.base import NO_GESTURE, Hand, SignRecognizer, load_recognizer

PACKAGE = Path(solarian_hand_signs.__file__).parent


def test_the_module_entry_point_loads_the_signs_module():
    from solarian_hand_signs.module import SignsModule

    (entry,) = [e for e in entry_points(group="solarian.modules") if e.name == "hand-signs"]
    assert entry.load() is SignsModule


def test_the_recognizer_entry_point_names_the_mediapipe_recognizer():
    # test_recognizers.py loads it.
    (entry,) = [e for e in entry_points(group="solarian.hand_sign_recognizers") if e.name == "mediapipe"]
    assert entry.value == "solarian_hand_signs.recognizers.mediapipe:MediaPipeRecognizer"


def test_the_shipped_templates_are_the_signs_one():
    templates = sorted(str(p.relative_to(PACKAGE / "templates")) for p in (PACKAGE / "templates").glob("*/*.yaml"))
    assert templates == ["modules/signs.yaml"]


def test_the_numbers_are_180():
    assert HandSignAction.REPORT == 180
    assert HandSignEvent.HAND_SIGN == 180


def test_the_model_and_its_license_ship():
    assert solarian_hand_signs.ASSETS == PACKAGE / "assets"
    assert (solarian_hand_signs.ASSETS / "gesture_recognizer.task").stat().st_size > 1_000_000
    assert "Apache License" in (solarian_hand_signs.ASSETS / "LICENSE-mediapipe-gesture-model").read_text()


def test_the_recognizer_contract():
    hand = Hand("Thumb_Up", 0.9, 0.1)
    with pytest.raises(AttributeError):
        hand.sign = "x"
    assert NO_GESTURE == "None"
    assert SignRecognizer({"a": 1}).cfg == {"a": 1}
    with pytest.raises(NotImplementedError):
        SignRecognizer({}).recognize(None, 1)


def test_an_unknown_recognizer_names_the_installed_ones():
    with pytest.raises(ValueError, match="no recognizer 'nope'.*mediapipe"):
        load_recognizer("nope")


def test_the_package_imports_without_mediapipe():
    code = "import sys; sys.modules['mediapipe'] = None; import solarian_hand_signs; print('ok')"
    result = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_no_module_imports_cv2_or_mediapipe_at_module_level():
    offenders = []
    for path in PACKAGE.rglob("*.py"):
        for node in ast.parse(path.read_text()).body:
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            offenders += [f"{path.name}: {n}" for n in names if n.split(".")[0] in {"cv2", "mediapipe"}]
    assert not offenders
