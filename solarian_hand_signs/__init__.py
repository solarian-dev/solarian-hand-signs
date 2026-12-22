"""Hand-sign commands for Solarian robots."""

from pathlib import Path

__version__ = "0.1.0"

#: The folder of the gesture model and its license.
ASSETS = Path(__file__).parent / "assets"

# Below ASSETS, which the MediaPipe recognizer imports from here.
from solarian_hand_signs.commands import SignCommands  # noqa: E402
from solarian_hand_signs.module import SignsModule  # noqa: E402
from solarian_hand_signs.skill import HandSignSkill  # noqa: E402

__all__ = ["ASSETS", "HandSignSkill", "SignCommands", "SignsModule"]
