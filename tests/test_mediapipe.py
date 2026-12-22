"""The MediaPipe recognizer: signs and directions read from a hand's landmarks."""

import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from solarian_hand_signs.recognizers import mediapipe as recognizer_module
from solarian_hand_signs.recognizers.mediapipe import MODEL, MediaPipeRecognizer, hands_in, sign_of

BAND = 30.0


def landmarks(rotate_deg=0.0, index_out=False, thumb_out=False, aspect=1.0):
    """21 MediaPipe landmarks of a right hand, palm to the camera, fingers up, turned ``rotate_deg`` counter-clockwise.

    The index is out (along the fingers) or curled, the middle, ring and
    little fingers curled, the thumb out (across the palm, to image-left
    unturned) or folded on the index. Normalized as MediaPipe gives them on
    a frame ``aspect`` (width / height) wide: x a share of the width.
    """
    points = {0: (0.0, 0.0), 1: (-0.03, 0.02), 2: (-0.05, 0.05)}
    points.update({3: (-0.08, 0.05), 4: (-0.11, 0.05)} if thumb_out else {3: (-0.04, 0.09), 4: (-0.02, 0.12)})
    for first, (x, y) in zip((5, 9, 13, 17), ((-0.03, 0.1), (0.0, 0.105), (0.025, 0.1), (0.05, 0.09))):
        out = index_out and first == 5
        rise = (0.04, 0.06, 0.08) if out else (0.03, 0.01, -0.01)
        points[first] = (x, y)
        points.update({first + 1 + i: (x, y + r) for i, r in enumerate(rise)})
    c, s = math.cos(math.radians(rotate_deg)), math.sin(math.radians(rotate_deg))
    # Math axes (y up) about the wrist, then image axes (y down) around the middle.
    return [
        SimpleNamespace(x=0.5 + (c * x - s * y) / aspect, y=0.5 - (s * x + c * y))
        for x, y in (points[i] for i in range(21))
    ]


@pytest.mark.parametrize(("rotate", "sign"), [
    (0, "Pointing_Up"), (180, "Pointing_Down"), (90, "Pointing_Left"), (-90, "Pointing_Right"),
    (20, "Pointing_Up"), (-110, "Pointing_Right"),
    (45, "None"), (-135, "None"),                       # between bands: nothing
])
def test_an_index_points_up_down_left_or_right_with_dead_bands_between(rotate, sign):
    for gesture in ("Pointing_Up", "None"):
        assert sign_of(gesture, landmarks(rotate, index_out=True), BAND, 1.0) == sign


@pytest.mark.parametrize(("rotate", "sign"), [
    (0, "Thumb_Left"), (180, "Thumb_Right"), (-90, "Thumb_Up"), (90, "Thumb_Down"),
    (-45, "None"), (-130, "None"),                     # a thumb half up is neither up nor a turn
])
def test_a_thumb_points_up_down_left_or_right_with_dead_bands_between(rotate, sign):
    # MediaPipe may call a thumb out sideways a fist: the thumb out says otherwise.
    for gesture in ("Thumb_Up", "Thumb_Down", "None", "Closed_Fist"):
        assert sign_of(gesture, landmarks(rotate, thumb_out=True), BAND, 1.0) == sign


def open_hand(rotate_deg=0.0, curled=(), reach=1.35, aspect=1.0):
    """``landmarks`` with the fingers out, each tip ``reach`` times as far from the wrist as its middle joint."""
    hand = landmarks(rotate_deg, aspect=aspect)
    for finger, (pip, tip) in enumerate(((6, 8), (10, 12), (14, 16), (18, 20))):
        if finger not in curled:
            hand[tip].x = 0.5 + reach * (hand[pip].x - 0.5)
            hand[tip].y = 0.5 + reach * (hand[pip].y - 0.5)
    return hand


@pytest.mark.parametrize("aspect", [1.0, 16 / 9])
@pytest.mark.parametrize(("rotate", "sign"), [
    (0, "Open_Palm"), (44, "Open_Palm"), (-44, "Open_Palm"),
    (46, "None"), (-46, "None"), (90, "None"), (-90, "None"), (180, "None"),  # sideways, or an arm hanging
])
def test_an_open_hand_without_a_gesture_is_a_palm_only_pointing_up(rotate, sign, aspect):
    assert sign_of("None", open_hand(rotate, aspect=aspect), BAND, aspect) == sign


def test_a_palm_needs_the_four_fingers_clearly_out():
    for finger in range(4):
        assert sign_of("None", open_hand(curled=(finger,)), BAND, 1.0) != "Open_Palm"
    assert sign_of("None", open_hand(reach=1.08), BAND, 1.0) == "None"
    assert sign_of("None", open_hand(reach=1.12), BAND, 1.0) == "Open_Palm"
    # A gesture MediaPipe does give is never turned into a palm.
    for gesture in ("Closed_Fist", "Victory", "ILoveYou", "Pointing_Up"):
        assert sign_of(gesture, open_hand(), BAND, 1.0) == gesture


def test_a_hand_seen_end_on_is_no_palm():
    hand = open_hand(180)
    hand[9].x, hand[9].y = hand[0].x, hand[0].y
    assert sign_of("None", hand, BAND, 1.0) == "None"


@pytest.mark.parametrize(("gesture", "stop_only"), [("None", True), ("Open_Palm", False)])
def test_only_a_palm_read_off_the_landmarks_is_for_stopping_alone(gesture, stop_only):
    result = SimpleNamespace(
        gestures=[[SimpleNamespace(category_name=gesture, score=0.9)]],
        handedness=[[SimpleNamespace(category_name="Right", score=0.8)]],
        hand_landmarks=[open_hand()],
    )
    [hand] = hands_in(result, BAND, 1.0)
    assert (hand.sign, hand.stop_only) == ("Open_Palm", stop_only)


def test_a_fist_a_palm_and_other_gestures_keep_their_name():
    for gesture in ("Open_Palm", "Victory", "ILoveYou"):
        assert sign_of(gesture, landmarks(0, thumb_out=True), BAND, 1.0) == gesture
    for gesture in ("Closed_Fist", "Open_Palm", "Victory", "ILoveYou"):
        assert sign_of(gesture, landmarks(90, index_out=True), BAND, 1.0) == gesture
    # A fist with the thumb folded stays a fist; no gesture so, nothing.
    assert sign_of("Closed_Fist", landmarks(0), BAND, 1.0) == "Closed_Fist"
    assert sign_of("None", landmarks(0), BAND, 1.0) == "None"


@pytest.mark.parametrize("aspect", [640 / 360, 640 / 480])
def test_the_bands_are_in_the_image_not_in_normalized_units(aspect):
    # On a wide frame normalized x is squashed: a 45 deg finger would read
    # steeper, an up or down one. In the frame's own units it is dead band.
    for rotate in (45, -135):
        assert sign_of("None", landmarks(rotate, index_out=True, aspect=aspect), BAND, aspect) == "None"
    for rotate in (-45, -135):
        assert sign_of("Thumb_Up", landmarks(rotate, thumb_out=True, aspect=aspect), BAND, aspect) == "None"
    if aspect > 1.7:  # 16:9: read in normalized units, the same thumb is a thumb up
        assert sign_of("Thumb_Up", landmarks(-45, thumb_out=True, aspect=aspect), BAND, 1.0) == "Thumb_Up"
    # Sideways 25 deg off horizontal is still sideways.
    assert sign_of("None", landmarks(-65, index_out=True, aspect=aspect), BAND, aspect) == "Pointing_Right"


def test_the_recognizers_hands_get_their_direction():
    result = SimpleNamespace(
        gestures=[[SimpleNamespace(category_name="Pointing_Up", score=0.8)]],
        handedness=[[SimpleNamespace(category_name="Right", score=0.7)]],
        hand_landmarks=[landmarks(-90, index_out=True, aspect=640 / 360)],
    )
    [hand] = hands_in(result, BAND, 640 / 360)
    assert hand.sign == "Pointing_Right" and hand.score == 0.8 and hand.area > 0.005


@pytest.mark.parametrize(("gesture", "hand", "sign"), [
    ("None", landmarks(-90, index_out=True), "Pointing_Right"),
    ("None", open_hand(), "Open_Palm"),
    ("Closed_Fist", landmarks(0, thumb_out=True), "Thumb_Left"),
])
def test_a_direction_read_off_no_gesture_or_a_fist_is_scored_by_the_hand_not_that_gesture(gesture, hand, sign):
    # MediaPipe is sure (0.95) of a sign the hand does not make; its handedness
    # is unsure (0.4), and that is the score the hand gets.
    result = SimpleNamespace(
        gestures=[[SimpleNamespace(category_name=gesture, score=0.95)]],
        handedness=[[SimpleNamespace(category_name="Right", score=0.4)]],
        hand_landmarks=[hand],
    )
    [read] = hands_in(result, BAND, 1.0)
    assert read.sign == sign and read.score == 0.4
    # A hand that keeps its gesture keeps its score.
    result.hand_landmarks = [landmarks(0)]
    [kept] = hands_in(result, BAND, 1.0)
    assert (kept.sign, kept.score) == (gesture, 0.95)


@pytest.mark.parametrize(("rotate", "expected"), [
    (-90, "Thumb_Up"), (90, "Thumb_Down"), (0, "Thumb_Left"), (180, "Thumb_Right"), (-45, "None"),
])
@pytest.mark.parametrize("gesture", ["None", "Closed_Fist"])
def test_a_protruding_thumb_with_a_slightly_occluded_fingertip(rotate, expected, gesture):
    hand = landmarks(rotate, thumb_out=True)
    # One curled fingertip gets placed just past its PIP, still well
    # inside the reach of an extended finger.
    hand[8].x = 0.5 + 1.04 * (hand[6].x - 0.5)
    hand[8].y = 0.5 + 1.04 * (hand[6].y - 0.5)
    assert sign_of(gesture, hand, BAND, 1.0) == expected


def test_a_side_on_fist_does_not_look_like_a_turn():
    hand = landmarks()
    hand[17].x = hand[5].x
    assert sign_of("Closed_Fist", hand, BAND, 1.0) == "Closed_Fist"


@pytest.mark.parametrize(("rotation", "gesture"), [
    (-128, "Thumb_Up"), (-52, "Thumb_Up"), (127, "Thumb_Down"), (53, "Thumb_Down"),
])
def test_leaning_vertical_thumb_needs_matching_classifier(rotation, gesture):
    hand = landmarks(rotation, thumb_out=True, aspect=16 / 9)
    assert sign_of(gesture, hand, BAND, 16 / 9) == gesture
    opposite = "Thumb_Down" if gesture == "Thumb_Up" else "Thumb_Up"
    assert sign_of(opposite, hand, BAND, 16 / 9) == "None"
    assert sign_of("None", hand, BAND, 16 / 9) == "None"


@pytest.mark.parametrize(("angle", "side"), [(122, "Left"), (47, "Right")])
def test_curved_side_thumb_needs_horizontal_knuckles_and_an_outward_tip(angle, side):
    hand = landmarks(thumb_out=True)
    if side == "Right":
        for point in hand:
            point.x = 1 - point.x
    hand[4].x = hand[2].x + 0.06 * math.cos(math.radians(angle))
    hand[4].y = hand[2].y - 0.06 * math.sin(math.radians(angle))
    assert sign_of("None", hand, BAND, 1) == f"Thumb_{side}"
    hand[17].x = hand[5].x
    assert sign_of("None", hand, BAND, 1) == "None"


@pytest.mark.parametrize("angle", [-133, -40, -28])
def test_downward_fist_and_classifier_override_a_curved_thumb(angle):
    hand = landmarks(90, thumb_out=True)
    hand[4].x = hand[2].x + 0.065 * math.cos(math.radians(angle))
    hand[4].y = hand[2].y - 0.065 * math.sin(math.radians(angle))
    assert sign_of("Thumb_Down", hand, BAND, 1) == "Thumb_Down"


def test_a_folded_thumb_does_not_turn_on_a_vertical_down_classification():
    hand = landmarks(90, thumb_out=True)
    hand[4].x = hand[2].x + 0.065
    hand[4].y = hand[2].y
    assert sign_of("Thumb_Down", hand, BAND, 1) == "None"


def test_unclassified_hand_remains_visible():
    result = SimpleNamespace(gestures=[[]], handedness=[[]], hand_landmarks=[landmarks(0)])
    hand, = hands_in(result, BAND, 1.)
    assert hand.score == 0.


def test_recognize_passes_the_frames_shape_band_and_timestamp(monkeypatch):
    pytest.importorskip("mediapipe")
    stamps = []
    result = SimpleNamespace(
        gestures=[[SimpleNamespace(category_name="None", score=0.9)]],
        handedness=[[SimpleNamespace(category_name="Right", score=0.8)]],
        hand_landmarks=[landmarks(45, index_out=True, aspect=16 / 9)],
    )
    fake = SimpleNamespace(recognize_for_video=lambda image, stamp: stamps.append(stamp) or result)
    monkeypatch.setattr(recognizer_module, "make_recognizer", lambda *args, **kwargs: fake)
    recognizer = MediaPipeRecognizer({"direction_band_deg": 30})
    frame = np.zeros((360, 640, 3), np.uint8)
    # Halfway between up and left, which only the frame's width / height tells.
    assert [hand.sign for hand in recognizer.recognize(frame, 7)] == ["None"]
    result.hand_landmarks = [landmarks(90, index_out=True, aspect=16 / 9)]
    assert [hand.sign for hand in recognizer.recognize(frame, 8)] == ["Pointing_Left"]
    assert stamps == [7, 8]


def test_the_real_recognizer_finds_no_hand_in_an_empty_frame():
    pytest.importorskip("mediapipe")
    recognizer = MediaPipeRecognizer({"direction_band_deg": 30})
    try:
        assert recognizer.recognize(np.zeros((480, 640, 3), np.uint8), 1) == []
    finally:
        recognizer.close()


@pytest.mark.parametrize("band", [0, 45])
def test_the_direction_band_is_between_0_and_45(band, monkeypatch):
    monkeypatch.setattr(recognizer_module, "make_recognizer", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="direction_band_deg"):
        MediaPipeRecognizer({"direction_band_deg": band})


def test_two_hands_are_asked_for_whatever_the_config_says(monkeypatch):
    asked = []
    monkeypatch.setattr(
        recognizer_module, "make_recognizer", lambda model_path, num_hands: asked.append((model_path, num_hands))
    )
    MediaPipeRecognizer({"direction_band_deg": 30, "num_hands": 1})
    assert asked == [(str(MODEL), 2)]


class FakeReader:
    """MediaPipe's reader: ``broken`` fails every read; ``close`` waits for ``let_go`` when given."""

    def __init__(self, broken=False, let_go=None):
        self.broken = broken
        self.let_go = let_go
        self.closing = threading.Event()
        self.closed_by = None

    def recognize_for_video(self, image, timestamp_ms):
        if self.broken:
            raise RuntimeError("Packet isn't the sole owner of the holder.")
        return SimpleNamespace(gestures=[], handedness=[], hand_landmarks=[])

    def close(self):
        self.closed_by = threading.current_thread()
        self.closing.set()
        if self.let_go is not None:
            assert self.let_go.wait(10)
        if self.broken:
            raise RuntimeError("the graph had errors")


@pytest.fixture
def readers(monkeypatch):
    """``readers(...)`` sets the readers MediaPipeRecognizer gets, in order; an exception is raised instead."""
    pytest.importorskip("mediapipe")

    def use(*made):
        left = list(made)

        def make(model_path, num_hands):
            reader = left.pop(0)
            if isinstance(reader, Exception):
                raise reader
            return reader

        monkeypatch.setattr(recognizer_module, "make_recognizer", make)
        return MediaPipeRecognizer({"direction_band_deg": BAND})

    return use


FRAME = np.zeros((48, 64, 3), np.uint8)


def test_a_reader_that_breaks_is_replaced_without_waiting_for_it_to_close(readers):
    # Closing one has taken 20 s on a robot's computer: the stop sign cannot wait for it.
    let_go = threading.Event()
    broken = FakeReader(broken=True, let_go=let_go)
    recognizer = readers(broken, FakeReader())
    start = time.monotonic()
    try:
        # The frame itself still fails: "no hands" would re-arm a held sign.
        with pytest.raises(RuntimeError, match="sole owner"):
            recognizer.recognize(FRAME, 1)
        assert recognizer.recognize(FRAME, 2) == []
        assert time.monotonic() - start < 0.5
        assert broken.closing.wait(5) and broken.closed_by is not threading.current_thread()
    finally:
        let_go.set()


def test_the_error_of_a_broken_reader_does_not_keep_it_alive(readers):
    # Its __del__ closes it too, and would do so on the skill's thread.
    recognizer = readers(FakeReader(broken=True), FakeReader())
    with pytest.raises(RuntimeError) as caught:
        recognizer.recognize(FRAME, 1)
    assert caught.value.__cause__ is None and caught.value.__context__ is None


def test_a_reader_that_cannot_be_replaced_yet_is_replaced_on_a_later_frame(readers):
    recognizer = readers(FakeReader(broken=True), OSError("no memory"), FakeReader())
    for timestamp in (1, 2):
        with pytest.raises(RuntimeError, match="sole owner"):
            recognizer.recognize(FRAME, timestamp)
    assert recognizer.recognize(FRAME, 3) == []


def test_readers_that_never_finish_closing_do_not_pile_up(readers):
    let_go = threading.Event()
    made = [FakeReader(broken=True, let_go=let_go) for _ in range(10)]
    recognizer = readers(*made)
    try:
        for timestamp in range(10):
            with pytest.raises(RuntimeError, match="sole owner"):
                recognizer.recognize(FRAME, timestamp)
        assert sum(reader.closing.wait(0.2) for reader in made) == recognizer_module.MAX_CLOSING
    finally:
        let_go.set()


def test_readers_that_did_close_make_room_for_more(readers):
    recognizer = readers(*(FakeReader(broken=True) for _ in range(recognizer_module.MAX_CLOSING + 2)), FakeReader())
    for timestamp in range(recognizer_module.MAX_CLOSING + 2):
        with pytest.raises(RuntimeError, match="sole owner"):
            recognizer.recognize(FRAME, timestamp)
        for thread in recognizer._closing:
            thread.join(5)
    assert recognizer.recognize(FRAME, 100) == []


def test_the_thread_that_closes_a_broken_reader_is_the_last_to_hold_it(monkeypatch):
    pytest.importorskip("mediapipe")
    dropped_by = []

    class Reader(FakeReader):
        def __del__(self):
            dropped_by.append(threading.current_thread().name)

    made = iter([True, False])
    monkeypatch.setattr(recognizer_module, "make_recognizer", lambda path, num_hands: Reader(broken=next(made)))
    recognizer = MediaPipeRecognizer({"direction_band_deg": BAND})
    with pytest.raises(RuntimeError):
        recognizer.recognize(FRAME, 1)
    for thread in recognizer._closing:
        thread.join(5)
    assert dropped_by == ["HandSignClose"]


def test_the_real_recognizer_reads_again_after_it_breaks(monkeypatch):
    pytest.importorskip("mediapipe")
    recognizer = MediaPipeRecognizer({"direction_band_deg": BAND})
    try:
        assert recognizer.recognize(FRAME, 1000) == []
        # Its timestamps have to go up: a real error, and it stays usable after.
        with pytest.raises(RuntimeError):
            recognizer.recognize(FRAME, 500)
        assert recognizer.recognize(FRAME, 1100) == []
    finally:
        recognizer.close()
