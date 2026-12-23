"""The MediaPipe recognizer: its canned gestures, plus directions and palms read from the hand's landmarks.

The directions (:func:`sign_of`) are an index finger pointing up, down, left
or right (``Pointing_Up``, ``Pointing_Down``, ``Pointing_Left``,
``Pointing_Right``) and a thumb doing the same (``Thumb_Up``, ``Thumb_Down``,
``Thumb_Left``, ``Thumb_Right``). Left and right are the image's, so frames
must not be mirrored: a person pointing to their right, facing the camera,
points to image-left. A hand MediaPipe gives no gesture, with its four fingers
out and pointing up, is an ``Open_Palm`` too.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Any

import numpy as np

from solarian_hand_signs import ASSETS
from solarian_hand_signs.recognizers.base import NO_GESTURE, Hand, SignRecognizer

logger = logging.getLogger(__name__)

MODEL = ASSETS / "gesture_recognizer.task"
#: Not configurable: with one hand the tracker could not tell a lone sign from a sign plus a palm.
NUM_HANDS = 2
#: Broken readers that may still be closing; with more, a broken one is not
#: replaced, and the skill gives up as with any recognizer that keeps failing.
MAX_CLOSING = 3
#: --no-deps: MediaPipe asks for opencv-contrib-python, which overwrites the opencv-python solarian pins.
INSTALL_HINT = (
    "hand_sign: the mediapipe recognizer needs MediaPipe. Install it with:\n"
    '  pip install --no-deps "mediapipe>=1.4,<2"\n'
    '  pip install "flatbuffers~=25.9"'
)
#: MediaPipe's hand landmarks (21 a hand): the wrist, the thumb's MCP and tip,
#: the index's MCP, PIP and tip, and the (PIP, tip) of the middle, ring and
#: little fingers.
WRIST, THUMB_MCP, THUMB_TIP = 0, 2, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP = 5, 6, 8, 9, 17
OTHER_FINGERS = ((10, 12), (14, 16), (18, 20))
#: Palm widths (index MCP to little-finger MCP) the thumb's tip must be from
#: the index's PIP to count as out of a fist.
THUMB_OUT = 0.5
#: An open palm read off the landmarks when MediaPipe gives no gesture: each
#: of the four fingers' tips at least this many times as far from the wrist as
#: its middle joint, and the hand within these deg of straight up in the
#: image. Fingers sideways or down there stay no gesture: a hand hanging open
#: is no stop (nor one holding a remote, seen leaning 53 deg), though one held out level towards a low camera can be.
#: ASSUMPTION: chosen on a few recordings of one person.
PALM_REACH = 1.1
PALM_BAND_DEG = 45.0
#: The canned gestures a direction is read under: a sideways or downward
#: finger reads as one of these, as none, or (a thumb out sideways, which no
#: canned class covers) as a fist; any other (a palm, a victory) stays.
POINTING_GESTURES = frozenset({"Pointing_Up", NO_GESTURE})
THUMB_GESTURES = frozenset({"Thumb_Up", "Thumb_Down"})
#: Gestures whose score says nothing of a direction read under them: a sign
#: read off one of these is scored by the hand's handedness instead.
UNSCORED_GESTURES = frozenset({NO_GESTURE, "Closed_Fist"})


def direction(tip: tuple[float, float], base: tuple[float, float], band_deg: float) -> str | None:
    """``Up``, ``Down``, ``Left`` or ``Right`` from ``base`` to ``tip`` in the image, or None between.

    ``tip`` and ``base`` are (x, y) in units equal on both axes (see
    :func:`to_square`). Within ``band_deg`` of vertical is up or down, within
    ``band_deg`` of horizontal left or right; the bands between are dead, so
    a thumb half up is neither a thumb up nor a turn. Image y grows downward.
    """
    angle = math.degrees(math.atan2(base[1] - tip[1], tip[0] - base[0]))
    if abs(abs(angle) - 90.0) <= band_deg:
        return "Up" if angle > 0 else "Down"
    if abs(angle) <= band_deg:
        return "Right"
    if abs(angle) >= 180.0 - band_deg:
        return "Left"
    return None


def to_square(landmarks, aspect: float) -> list[tuple[float, float]]:
    """MediaPipe's normalized landmarks as (x, y) in frame heights, so both axes have one unit.

    Normalized x is a share of the frame's width and y of its height; on a
    frame ``aspect`` (width / height) wide, angles and distances taken on them
    would be stretched (a 45 deg finger on a 16:9 frame reads 60 deg).
    """
    return [(p.x * aspect, p.y) for p in landmarks]


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _extended(landmarks, pip: int, tip: int) -> bool:
    """Whether a finger is out: its tip farther from the wrist than its middle joint, whichever way the hand faces."""
    wrist = landmarks[WRIST]
    return _distance(landmarks[tip], wrist) > _distance(landmarks[pip], wrist)


def _protruding_thumb(landmarks) -> bool:
    """A thumb outside a curled hand, including a fist seen on edge."""
    wrist = landmarks[WRIST]
    # The apparent knuckle width can shrink almost to zero in profile.
    scale = max(
        _distance(landmarks[INDEX_MCP], landmarks[PINKY_MCP]),
        0.65 * _distance(wrist, landmarks[MIDDLE_MCP]),
    )
    reach = _distance(landmarks[THUMB_TIP], landmarks[INDEX_PIP])
    if not scale or reach <= THUMB_OUT * scale:
        return False
    # Allow one partly hidden tip slightly beyond its PIP only with a
    # clearly protruding thumb. A fully extended index remains a pointer.
    uncertain = 0
    for pip, tip in ((INDEX_PIP, INDEX_TIP), *OTHER_FINGERS):
        joint = _distance(wrist, landmarks[pip])
        end = _distance(wrist, landmarks[tip])
        if end > 1.08 * joint:
            return False
        uncertain += end > joint
    return uncertain == 0 or (uncertain == 1 and reach > 0.8 * scale)


def _upright_palm(landmarks) -> bool:
    """Four fingers out and the hand pointing up in the image, whichever side of it faces the camera."""
    wrist, middle = landmarks[WRIST], landmarks[MIDDLE_MCP]
    if wrist == middle or abs(math.degrees(math.atan2(middle[0] - wrist[0], wrist[1] - middle[1]))) > PALM_BAND_DEG:
        return False
    return all(
        _distance(landmarks[tip], wrist) > PALM_REACH * _distance(landmarks[pip], wrist)
        for pip, tip in ((INDEX_PIP, INDEX_TIP), *OTHER_FINGERS)
    )


def _thumb_sign(gesture: str, points, band_deg: float) -> str:
    """Resolve an oblique thumb only when a second cue agrees."""
    tip, base = points[THUMB_TIP], points[THUMB_MCP]
    if tip == base:
        return NO_GESTURE
    index, pinky = points[INDEX_MCP], points[PINKY_MCP]
    width = _distance(index, pinky)
    # A hand seen edge-on gives no reliable knuckle axis.
    visible = width > 0 and width >= 0.65 * _distance(points[WRIST], points[MIDDLE_MCP])
    side = direction(index, pinky, band_deg) if visible else None
    way = direction(tip, base, band_deg)
    if gesture in THUMB_GESTURES and side in ("Up", "Down") and gesture == f"Thumb_{side}":
        # A downward thumb can curve nearly horizontal on camera. Prefer
        # two agreeing cues and a tip pointing that way over a false turn.
        outward = 1 if side == "Down" else -1
        if outward * (tip[1] - base[1]) > 0.2 * width:
            return gesture
        return NO_GESTURE
    if way is not None:
        return f"Thumb_{way}"
    # In the webcam a vertical thumb can lean 35-39 degrees. Allow
    # that only for the matching classifier, keeping diagonals neutral.
    if gesture in THUMB_GESTURES:
        vertical = direction(tip, base, min(39.9, band_deg + 10))
        return gesture if gesture == f"Thumb_{vertical}" else NO_GESTURE
    # A sideways thumb can curve up from the fist. Require a horizontal
    # row of knuckles and the tip extending past the index on that side.
    if side in ("Left", "Right"):
        outward = 1 if side == "Right" else -1
        if outward * (tip[0] - index[0]) > 0.25 * width and outward * (tip[0] - base[0]) > 0.2 * width:
            return f"Thumb_{side}"
    return NO_GESTURE


def sign_of(gesture: str, landmarks, band_deg: float, aspect: float) -> str:
    """The sign a hand makes: MediaPipe's ``gesture``, or a direction or an open palm its landmarks give.

    ``landmarks`` are MediaPipe's normalized ones, on a frame ``aspect``
    (width / height) wide. A pointing index (MediaPipe's ``Pointing_Up``, or
    no gesture with the index out and the other three fingers curled) is
    ``Pointing_`` and the direction from the index's MCP to its tip. A thumb
    (``Thumb_Up``, ``Thumb_Down``, or no gesture or a fist with the four
    fingers curled and the thumb out) is ``Thumb_`` and the direction from the
    thumb's MCP to its tip, with the extra cues in :func:`_thumb_sign`.
    No gesture with the four fingers out and the hand pointing up is
    ``Open_Palm`` (:func:`_upright_palm`): MediaPipe can miss one that
    leans, or that a low camera sees from below. Any other gesture stays, a fist with
    its thumb folded included.
    ASSUMPTION until tried on people at a robot's distance: that a thumb out
    ends farther than :data:`THUMB_OUT` palm widths from the curled index's
    middle joint, and a fist's, lying on that finger, does not; and that
    MediaPipe calls a sideways thumb a fist or no gesture.
    """
    if gesture not in POINTING_GESTURES | THUMB_GESTURES | UNSCORED_GESTURES:
        return gesture
    landmarks = to_square(landmarks, aspect)
    if gesture in THUMB_GESTURES or (gesture in UNSCORED_GESTURES and _protruding_thumb(landmarks)):
        return _thumb_sign(gesture, landmarks, band_deg)
    if gesture == NO_GESTURE and _upright_palm(landmarks):
        return "Open_Palm"
    others_curled = not any(_extended(landmarks, pip, tip) for pip, tip in OTHER_FINGERS)
    index_out = _extended(landmarks, INDEX_PIP, INDEX_TIP)
    if gesture == "Pointing_Up" or (gesture == NO_GESTURE and index_out and others_curled):
        way = direction(landmarks[INDEX_TIP], landmarks[INDEX_MCP], band_deg)
        return NO_GESTURE if way is None else f"Pointing_{way}"
    return gesture


def make_recognizer(model_path: str, num_hands: int):
    """MediaPipe's gesture recognizer in video mode; imported here so the package loads without it."""
    try:
        import mediapipe as mp
    except ImportError as error:
        raise ImportError(INSTALL_HINT) from error

    options = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=num_hands,
    )
    return mp.tasks.vision.GestureRecognizer.create_from_options(options)


def hands_in(result, band_deg: float, aspect: float) -> list[Hand]:
    """The hands of a GestureRecognizerResult on a frame ``aspect`` (width / height) wide.

    Each has its sign (:func:`sign_of`), a score and its landmarks' bounding
    box as a share of the image. The score is the best gesture's, unless the
    sign is a direction or a palm read off no gesture or a fist: that gesture's score
    is how sure MediaPipe is of a sign the hand does not make, so the hand's
    handedness score stands in, low on a blurred or half-seen hand.
    ASSUMPTION until tried on a robot: that it is low enough there for
    ``min_score`` to drop such hands.

    A palm read off no gesture is ``stop_only``: the rule is loose because a
    false stop is safe, and a false command is not. Handedness was not seen
    under 0.5, so the default ``palm.min_score`` drops none of these palms:
    only the fingers and ``palm.frames`` do.
    """
    hands = []
    for gestures, handedness, landmarks in zip(result.gestures, result.handedness, result.hand_landmarks):
        if not gestures:
            # Landmarks without a category still mean a hand is visible.
            hands.append(Hand(NO_GESTURE, 0.0, 0.0))
            continue
        xs = [p.x for p in landmarks]
        ys = [p.y for p in landmarks]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        gesture = gestures[0]
        sign = sign_of(gesture.category_name, landmarks, band_deg, aspect)
        read_off = gesture.category_name in UNSCORED_GESTURES and sign not in UNSCORED_GESTURES
        score = handedness[0].score if read_off else gesture.score
        hands.append(Hand(sign, float(score), float(area), stop_only=read_off and sign == "Open_Palm"))
    return hands


def close_reader(holder: list) -> None:
    """Close the reader in ``holder``, taken out of it so that no other thread is left with it."""
    try:
        holder.pop().close()
    except Exception as error:  # noqa: BLE001 - one that broke may fail to close too
        logger.debug("hand_sign: a broken MediaPipe reader failed to close: %s", error)


class MediaPipeRecognizer(SignRecognizer):
    """MediaPipe's gesture recognizer; ``direction_band_deg`` is how far off an axis still counts as a direction."""

    signs = frozenset({
        "Open_Palm", "Closed_Fist", "Victory", "ILoveYou",
        "Thumb_Up", "Thumb_Down", "Thumb_Left", "Thumb_Right",
        "Pointing_Up", "Pointing_Down", "Pointing_Left", "Pointing_Right",
    })

    def __init__(self, cfg: dict[str, Any]):
        super().__init__(cfg)
        self._band_deg = float(cfg["direction_band_deg"])
        # From 45 on the up and the sideways bands meet: a thumb half up would be both.
        if not 0.0 < self._band_deg < 45.0:
            raise ValueError(f"hand_sign: direction_band_deg is between 0 and 45, got {self._band_deg}")
        self._recognizer = make_recognizer(str(MODEL), num_hands=NUM_HANDS)
        self._closing: list[threading.Thread] = []

    def recognize(self, frame: np.ndarray, timestamp_ms: int) -> list[Hand]:
        import mediapipe as mp

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        broken = None
        try:
            result = self._recognizer.recognize_for_video(image, timestamp_ms)
        except Exception as error:  # noqa: BLE001 - whatever broke it, it has to be replaced
            broken = f"MediaPipe: {error}"
        if broken is not None:
            self._replace()
            # Not "no hands", which would re-arm a sign still held. And not the
            # error itself: its traceback would keep the broken reader alive.
            raise RuntimeError(broken)
        return hands_in(result, self._band_deg, aspect=frame.shape[1] / frame.shape[0])

    def _replace(self) -> None:
        """Put a new reader in place of one that broke, which fails on every later frame.

        MediaPipe can end a reader mid-stream with "Packet isn't the sole
        owner of the holder". The broken one closes on a thread of its own:
        that can take many seconds on a robot's computer, with no stop sign
        meanwhile.
        """
        self._closing = [thread for thread in self._closing if thread.is_alive()]
        if len(self._closing) >= MAX_CLOSING:
            return
        try:
            new = make_recognizer(str(MODEL), num_hands=NUM_HANDS)
        except Exception as error:  # noqa: BLE001 - the next frame tries again
            logger.warning("hand_sign: could not replace a broken MediaPipe reader: %s", error)
            return
        holder = [self._recognizer]
        self._recognizer = new
        thread = threading.Thread(target=close_reader, args=(holder,), name="HandSignClose", daemon=True)
        self._closing.append(thread)
        thread.start()

    def close(self) -> None:
        self._recognizer.close()
