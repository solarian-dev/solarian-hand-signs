"""HandSignSkill: where its frames and its config come from, and what it reports."""

import datetime
import importlib.util
import logging
import sys
import threading
import time
from multiprocessing.managers import SharedMemoryManager
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from solarian.core.action import ActionType, ModuleAction
from solarian.core.execution import ExecutionMode, ExecutionPlace
from solarian.core.skill import SkillFailed
from solarian.utils.shared_memory.action_queue import ModuleActionQueue

import solarian_hand_signs
from solarian_hand_signs import skill as hand_sign
from solarian_hand_signs.action import HandSignAction
from solarian_hand_signs.recognizers import mediapipe as mediapipe_recognizer
from solarian_hand_signs.recognizers.base import Hand, SignRecognizer
from solarian_hand_signs.skill import HandSignSkill
from solarian_hand_signs.tracker import SignTracker

THUMB = Hand("Thumb_Up", 0.9, 0.05)
PALM = Hand("Open_Palm", 0.9, 0.05)
STAND = {"skill": "posture", "params": {"posture": "stand_up"}}
URL = "rtsp://camera.local/stream"


class FakeRecognizer(SignRecognizer):
    """Says what the test puts in ``hands`` for every frame."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.hands = []
        self.frames = []
        self.timestamps = []
        self.error = None
        self.closed = False

    def recognize(self, frame, timestamp_ms):
        self.frames.append(frame)
        self.timestamps.append(timestamp_ms)
        if self.error is not None:
            raise self.error
        return list(self.hands)

    def close(self):
        self.closed = True


class Camera:
    """A camera module's observation buffer; a new frame on every read unless ``stamp`` is fixed."""

    def __init__(self):
        self.reads = 0
        self.stamp = None

    def latest(self):
        self.reads += 1
        stamp = self.reads if self.stamp is None else self.stamp
        return {"image": SimpleNamespace(value=np.full((48, 64, 3), 100, np.uint8), timestamp=stamp)}


class FakeCapture:
    """A cv2.VideoCapture that gives ``frames``, then fails or, with ``blocked``, never returns until ``unblock``."""

    def __init__(self, frames=(), blocked=False, opened=True):
        self.frames = list(frames)
        self.blocked = blocked
        self.opened = opened
        self.args = None
        self.drained = threading.Event()
        self.unblock = threading.Event()
        self.released_by = []

    def __call__(self, *args):
        self.args = args
        return self

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return 0.0

    def read(self):
        if self.frames:
            return True, np.full((4, 4, 3), self.frames.pop(0), np.uint8)
        self.drained.set()
        if self.blocked:
            self.unblock.wait()
        return False, None

    def release(self):
        self.released_by.append(threading.current_thread())


@pytest.fixture
def conf(tmp_path, monkeypatch):
    """An empty project; ``conf(yaml)`` writes its conf/skills/hand_sign.yaml."""
    monkeypatch.setenv("SOLARIAN_CONF_PATH", str(tmp_path / "conf"))
    (tmp_path / "conf" / "skills").mkdir(parents=True)

    def write(text):
        (tmp_path / "conf" / "skills" / "hand_sign.yaml").write_text(text)

    return write


@pytest.fixture
def make(conf, captures, monkeypatch):  # captures: its threads end after the teardowns here
    """Build and set up a skill with a FakeRecognizer and ``overrides`` over its config; torn down at the end."""
    built = []
    monkeypatch.setattr(hand_sign, "load_recognizer", lambda name: FakeRecognizer)

    def build(cls=HandSignSkill, queue=None, camera=None, **overrides):
        config = {**cls.load_config(), **overrides}
        monkeypatch.setattr(cls, "load_config", classmethod(lambda cls: config))
        s = cls(params={"camera": "head_camera", "signs": "signs"})
        s.observations = {"head_camera": camera or Camera()}
        s.action_queues = {} if queue is None else {"signs": queue}
        built.append(s)
        s.setup()
        return s

    yield build
    for s in built:
        s.teardown()


@pytest.fixture
def skill(make):
    return make(commands={"Thumb_Up": STAND})


@pytest.fixture
def captures(monkeypatch):
    """Put a FakeCapture in cv2's place; blocked reads are let go at the end."""
    made = []

    def use(**kwargs):
        capture = FakeCapture(**kwargs)
        made.append(capture)
        monkeypatch.setattr(cv2, "VideoCapture", capture)
        return capture

    before = set(threading.enumerate())
    yield use
    for capture in made:
        capture.unblock.set()
    for thread in set(threading.enumerate()) - before:
        thread.join(5)
        assert not thread.is_alive(), thread.name


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(hand_sign.time, "monotonic", lambda: now[0])
    return now


def all_reports(actions):
    return [a.data["signs"]["params"] for a in actions or []]


def reports(actions):
    """Without the sign of life, which has its own tests."""
    return [r for r in all_reports(actions) if r["kind"] != "alive"]


def lower_hands(skill, clock):
    """What a new skill wants to see before it takes a command."""
    skill._recognizer.hands = []
    for _ in range(12):
        clock[0] += 0.1
        skill.control_step(0.1)


def wait_for(condition, timeout=5.0):
    end = time.perf_counter() + timeout
    while not (result := condition()):
        assert time.perf_counter() < end, "timed out"
        time.sleep(0.005)
    return result


# ---- reports -----------------------------------------------------------------

def test_the_skill_claims_nothing_and_runs_on_the_robot_by_default():
    s = HandSignSkill(params={"camera": "head_camera", "signs": "signs"})
    assert s.commanded_module_names() == set()
    assert HandSignSkill.execution_place.is_remote and not HandSignSkill.ends_by_itself
    assert HandSignSkill.execution_mode is ExecutionMode.THREAD
    assert HandSignSkill.registry_name() == "hand_sign"


def test_a_palm_reaches_the_signs_module_and_nothing_else(skill):
    skill._recognizer.hands = [PALM]
    actions = [a for _ in range(3) for a in (skill.control_step(0.1) or []) if reports([a])]
    assert len(actions) == 1 and actions[0].action_type == ActionType.MODULE_ACTION
    # Only the signs module: any other queue has the robot loop as its writer.
    assert actions[0].data == {
        "signs": {"action_type": HandSignAction.REPORT, "data": {}, "params": {"kind": "stop", "sign": "Open_Palm"}},
    }
    stamps = skill._recognizer.timestamps
    assert len(stamps) == 3 and stamps == sorted(set(stamps)) and skill._last_ms == stamps[-1]


def test_a_command_reaches_the_signs_module_only(skill, clock):
    lower_hands(skill, clock)
    skill._recognizer.hands = [THUMB]
    sent = []
    for _ in range(35):
        clock[0] += 0.1
        sent += [a for a in skill.control_step(0.1) or [] if reports([a])]
    assert [set(a.data) for a in sent] == [{"signs"}, {"signs"}]
    assert reports(sent) == [
        {"kind": "seen", "sign": "Thumb_Up", **STAND},
        {"kind": "command", "sign": "Thumb_Up", **STAND},
    ]


def test_a_sign_held_through_a_restart_does_not_command_again(skill, clock):
    def hold(hands, frames):
        skill._recognizer.hands = hands
        kinds = []
        for _ in range(frames):
            clock[0] += 0.1
            kinds += [r["kind"] for r in reports(skill.control_step(0.1))]
        return kinds

    hold([], 12)
    assert hold([THUMB], 33) == ["seen", "command"]
    skill.teardown()
    skill.setup()
    assert hold([THUMB], 60) == []
    # The stop sign waits for nothing.
    skill.teardown()
    skill.setup()
    assert hold([PALM], 3) == ["stop"]
    hold([], 12)
    assert hold([THUMB], 33) == ["seen", "command"]


def test_a_bad_frame_is_skipped_and_only_a_run_of_them_ends_the_skill(skill):
    recognizer = skill._recognizer
    recognizer.error = RuntimeError("bad frame")
    for _ in range(hand_sign.MAX_ERRORS - 1):
        assert not reports(skill.control_step(0.1))
    assert skill._errors == hand_sign.MAX_ERRORS - 1 == 19
    recognizer.error, recognizer.hands = None, [PALM]
    assert [a for _ in range(3) for a in reports(skill.control_step(0.1))]
    assert skill._errors == 0
    recognizer.error = RuntimeError("model gone")
    for _ in range(hand_sign.MAX_ERRORS - 1):
        skill.control_step(0.1)
    with pytest.raises(SkillFailed, match="model gone"):
        skill.control_step(0.1)


def test_webcam_feedback_never_delays_a_palm_stop(skill, monkeypatch, clock):
    monkeypatch.setattr(skill, "_frame", lambda: np.full((48, 64, 3), 100, np.uint8))
    monkeypatch.setattr(skill, "_webcam", SimpleNamespace(release=lambda: None))
    lower_hands(skill, clock)
    skill._next_progress = 0.0
    skill._recognizer.hands = [THUMB]
    assert reports(skill.control_step(0.1)) == [{"kind": "progress", "status": "Thumb_Up 0.0/3s"}]
    clock[0] += 0.2
    assert not reports(skill.control_step(0.1))
    clock[0] += 0.05
    assert reports(skill.control_step(0.1)) == [{"kind": "progress", "status": "Thumb_Up 0.2/3s"}]
    skill._recognizer.hands = [PALM]
    assert not reports(skill.control_step(0.1))
    assert not reports(skill.control_step(0.1))
    skill._next_progress = 0.0
    assert reports(skill.control_step(0.1)) == [{"kind": "stop", "sign": "Open_Palm"}]


# ---- the sign of life --------------------------------------------------------

def alive(skill, clock, seconds):
    """The (time, seeing) of every alive report over ``seconds`` at 10 Hz."""
    start, seen = clock[0], []
    for _ in range(round(seconds * 10)):
        seen += [(round(clock[0] - start, 1), r["seeing"])
                 for r in all_reports(skill.control_step(0.1)) if r["kind"] == "alive"]
        clock[0] += 0.1
    return seen


def test_it_says_it_sees_twice_a_second(skill, clock):
    seen = alive(skill, clock, 10)
    assert 16 <= len(seen) <= 21 and all(seeing for _, seeing in seen)
    assert max(b[0] - a[0] for a, b in zip(seen, seen[1:])) <= 0.61


def test_it_says_it_is_blind_once_no_frame_came_for_2_s(skill, clock):
    alive(skill, clock, 3)
    skill.observations = {}
    seen = alive(skill, clock, 6)
    blind = [t for t, seeing in seen if not seeing]
    assert 1.8 <= blind[0] <= 2.6 and all(not seeing for t, seeing in seen if t >= blind[0])
    skill.observations = {"head_camera": Camera()}
    assert alive(skill, clock, 1)[-1][1]


def test_before_its_first_frame_it_claims_nothing_then_blindness(skill, clock):
    skill.observations = {}
    seen = alive(skill, clock, 5)
    assert 1.9 <= seen[0][0] <= 2.2 and not any(seeing for _, seeing in seen)


def test_a_frame_the_recognizer_fails_on_is_not_seen(skill, clock):
    skill.frequency = 2.0
    alive(skill, clock, 1)
    skill._recognizer.error = RuntimeError("bad frame")
    skill._errors = -100  # more than enough failures left
    assert not alive(skill, clock, 4)[-1][1]


def show(skill, clock, frame):
    skill.observations = {"head_camera": SimpleNamespace(latest=lambda: {
        "image": SimpleNamespace(value=frame, timestamp=clock[0])})}


def dark_frame(level):
    """Noise up to ``level`` with a few hot pixels, as a covered lens gives."""
    frame = np.random.default_rng(0).integers(0, level + 1, (360, 640, 3), np.uint8)
    frame[::90, ::160] = 69
    return frame


BLACK = np.zeros((48, 64, 3), np.uint8)
LIT = np.full((48, 64, 3), 100, np.uint8)
TOO_DARK = pytest.mark.parametrize("frame", [
    BLACK,  # what a camera module gives while its stream is down
    dark_frame(6),  # a webcam covered with a finger, or in a dark room
    np.full((48, 64, 3), (16, 1, 0), np.uint8),  # a little light through a finger: red, and as dark
])


@TOO_DARK
def test_frames_too_dark_to_show_a_hand_are_not_seen(skill, clock, frame):
    alive(skill, clock, 1)
    show(skill, clock, frame)
    assert not alive(skill, clock, 4)[-1][1]


def test_a_dim_frame_is_seen(skill, clock):
    # MediaPipe still finds a hand at about 30.
    show(skill, clock, dark_frame(30))
    assert all(seeing for _, seeing in alive(skill, clock, 4))


def test_a_dark_frame_with_a_hand_in_it_is_seen(skill, clock):
    show(skill, clock, dark_frame(6))
    skill._recognizer.hands = [THUMB]
    assert all(seeing for _, seeing in alive(skill, clock, 4))


def watch(skill, clock, hands, seconds, frame=LIT):
    """The kinds reported in ``seconds`` at 10 Hz of ``frame``, with ``hands`` found in it."""
    show(skill, clock, frame)
    skill._recognizer.hands = hands
    kinds = []
    for _ in range(round(seconds * 10)):
        clock[0] += 0.1
        kinds += [r["kind"] for r in reports(skill.control_step(0.1))]
    return kinds


@TOO_DARK
def test_a_sign_kept_up_through_a_dark_spell_commands_only_once(skill, clock, frame):
    watch(skill, clock, [], 1.2)
    assert watch(skill, clock, [THUMB], 3.2) == ["seen", "command"]
    watch(skill, clock, [], 5, frame)
    assert watch(skill, clock, [THUMB], 7) == []
    watch(skill, clock, [], 1.2)  # now the hand does come down
    assert watch(skill, clock, [THUMB], 3.2) == ["seen", "command"]


def test_a_dark_frame_restarts_the_wait_for_the_hand_to_come_down(skill, clock):
    watch(skill, clock, [], 1.2)
    watch(skill, clock, [THUMB], 3.2)
    watch(skill, clock, [], 0.8)
    watch(skill, clock, [], 0.1, BLACK)
    watch(skill, clock, [], 0.8)
    assert watch(skill, clock, [THUMB], 7) == []


def test_a_dark_frame_is_forgiven_in_a_held_sign(skill, clock):
    watch(skill, clock, [], 1.2)
    watch(skill, clock, [THUMB], 2)
    watch(skill, clock, [], 0.1, BLACK)
    assert watch(skill, clock, [THUMB], 1.2) == ["command"]


def test_a_dark_frame_breaks_a_run_of_palms(skill, clock):
    watch(skill, clock, [PALM], 0.2)
    watch(skill, clock, [], 0.1, BLACK)
    assert watch(skill, clock, [PALM], 0.2) == []
    assert watch(skill, clock, [PALM], 0.1) == ["stop"]
    watch(skill, clock, [], 0.1, BLACK)
    assert watch(skill, clock, [PALM], 0.3) == ["stop"]


def test_a_palm_found_in_the_dark_still_stops(skill, clock):
    assert watch(skill, clock, [PALM], 0.3, dark_frame(6)) == ["stop"]


def test_a_skill_told_to_stop_gives_no_more_signs_of_life(skill, clock):
    # A recognition stuck past the robot's patience still ends its step, beside the skill that replaced it.
    skill.request_stop()
    assert alive(skill, clock, 2) == []
    skill._recognizer.hands = [PALM]
    assert [r["kind"] for _ in range(3) for r in all_reports(skill.control_step(0.1))] == ["stop"]


def test_a_skill_told_to_stop_while_it_recognizes_gives_no_more_commands(skill, clock):
    lower_hands(skill, clock)
    assert watch(skill, clock, [THUMB], 3.0) == ["seen"]
    recognize = skill._recognizer.recognize

    def told_meanwhile(*args):
        skill.request_stop()
        return recognize(*args)

    skill._recognizer.recognize = told_meanwhile
    assert watch(skill, clock, [THUMB], 0.5) == []


def test_it_comes_after_a_stop_of_the_same_step(skill, clock):
    skill._recognizer.hands = [PALM]
    skill.control_step(0.1)
    skill.control_step(0.1)
    skill._next_alive = 0.0
    assert [r["kind"] for r in all_reports(skill.control_step(0.1))] == ["stop", "alive"]


# ---- a camera module ---------------------------------------------------------

def test_a_frame_already_seen_is_not_recognized_again(skill):
    skill.observations["head_camera"].stamp = 7
    for _ in range(5):
        skill.control_step(0.1)
    recognizer = skill._recognizer
    assert len(recognizer.timestamps) == 1
    skill.teardown()
    assert recognizer.closed


def test_a_frame_read_again_with_its_age_restamped_is_still_the_same_frame(skill):
    # A camera that stamps a frame now minus its age drifts by microseconds
    # between two reads of the one frame; frames 1/30 s apart are new.
    camera = skill.observations["head_camera"]
    for read in range(8):
        camera.stamp = 7 + 3e-6 * read + (1 / 30 if read > 3 else 0)
        skill.control_step(0.1)
    assert hand_sign.SAME_FRAME_S == 5e-3
    assert len(skill._recognizer.timestamps) == 2


@pytest.mark.parametrize("silence", ["no buffer", "no observation", "the same frame"])
def test_a_silent_camera_module_warns_once_and_keeps_running(skill, clock, caplog, silence):
    camera = skill.observations["head_camera"]
    silent = {
        "no buffer": {},
        "no observation": {"head_camera": SimpleNamespace(latest=lambda: None)},
        "the same frame": {"head_camera": camera},
    }[silence]
    message = "hand_sign: no new frame from 'head_camera' for 2 s; the stop sign does not work"

    def warnings():
        return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]

    camera.stamp = 101
    skill.control_step(0.1)
    skill.observations = silent
    clock[0] += 1.9
    skill.control_step(0.1)
    assert warnings() == []
    for _ in range(30):
        clock[0] += 0.2
        assert not reports(skill.control_step(0.1))
    assert warnings() == [message]
    skill.observations, camera.stamp = {"head_camera": camera}, 102
    skill.control_step(0.1)
    assert len(skill._recognizer.timestamps) == 2
    skill.observations = silent
    clock[0] += 2.1
    skill.control_step(0.1)
    skill.control_step(0.1)
    assert warnings() == [message] * 2


def test_the_image_field_is_the_projects_to_name(make):
    image = SimpleNamespace(value=np.full((4, 4, 3), 7, np.uint8), timestamp=1.0)
    s = make(image_field="rgb_image", camera=SimpleNamespace(latest=lambda: {"rgb_image": image}))
    image.timestamp = 1.1
    s.control_step(0.1)
    assert s._recognizer.frames[0] is image.value


def test_a_camera_without_the_image_field_says_which_it_has(skill):
    skill.observations = {"head_camera": SimpleNamespace(latest=lambda: {"rgb_image": None, "depth": None})}
    with pytest.raises(SkillFailed) as failure:
        skill.control_step(0.1)
    for part in ("'head_camera'", "'image'", "image_field", "depth, rgb_image"):
        assert part in str(failure.value)


def test_cv2_is_not_imported_without_a_webcam(make, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    s = make()
    assert s._webcam is None
    s.control_step(0.1)
    assert len(s._recognizer.timestamps) == 1


# ---- a webcam source ---------------------------------------------------------

@pytest.mark.parametrize(("webcam", "source"), [(0, 0), ("0", 0), (URL, URL), ("clip.mp4", "clip.mp4")])
def test_webcam_accepts_an_index_or_a_source(make, captures, webcam, source):
    capture = captures()
    make(webcam=webcam)
    assert capture.args[0] == source and type(capture.args[0]) is type(source)
    assert (len(capture.args) == 1) == isinstance(source, int)


@pytest.mark.parametrize("webcam", [True, False, 1.5])
def test_a_webcam_that_is_neither_fails_setup(make, captures, webcam):
    capture = captures()
    with pytest.raises(ValueError, match="webcam"):
        make(webcam=webcam)
    assert capture.args is None


@pytest.mark.parametrize("webcam", [
    "rtsp://me:pass@word" + "@camera.local/stream",
    URL + "?user=me&key=word",
    "rtsp://camera.local/user=me&key=word&channel=1.sdp",
    "rtsp://camera.local/stream?token=" + "x" * 2000,
])
def test_a_webcam_that_does_not_open_fails_setup_without_its_password(make, captures, webcam):
    captures(opened=False)
    with pytest.raises(SkillFailed) as failure:
        make(webcam=webcam)
    assert str(failure.value) == "hand_sign: cannot open webcam rtsp://camera.local"


@pytest.mark.parametrize("webcam", ["rtsp://me:pa/ss" + "@camera.local/stream", URL + "?user=a" + "@b&key=word"])
def test_a_url_whose_host_is_unclear_is_named_by_its_scheme_only(webcam):
    assert hand_sign.source_name(webcam) == "rtsp://..."


@pytest.mark.parametrize("webcam", [0, "0", "clip.mp4", "file:///clips/a@b.mp4"])
def test_a_source_that_is_no_stream_keeps_its_name(webcam):
    assert hand_sign.source_name(webcam) == str(webcam)


def test_a_string_source_is_opened_with_short_timeouts_and_released_by_its_reader(make, captures):
    capture = captures()
    s = make(webcam=URL)
    assert capture.args == (
        URL, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2000],
    )
    recognizer = s._recognizer
    s.teardown()
    [thread] = capture.released_by
    assert thread is not threading.current_thread() and thread.daemon and not thread.is_alive()
    assert recognizer.closed


def test_a_webcam_that_gives_no_frame_is_skipped(skill, monkeypatch):
    monkeypatch.setattr(skill, "_webcam", SimpleNamespace(read=lambda: (False, None), release=lambda: None))
    assert not reports(skill.control_step(0.1))
    assert skill._recognizer.timestamps == []


def test_a_stream_gives_its_newest_frame_not_its_backlog(make, captures):
    capture = captures(frames=[1, 2, 3, 4])
    s = make(webcam=URL)
    assert capture.drained.wait(5)
    assert s._frame().max() == 4
    assert s._frame() is None


def test_a_webcam_frame_reaches_the_recognizer_in_rgb(make, captures):
    capture = captures()
    capture.read = lambda: (True, np.full((4, 4, 3), (255, 0, 0), np.uint8))  # blue, in OpenCV's BGR
    s = make(webcam=0)
    wait_for(lambda: s.control_step(0.1) or s._recognizer.frames)
    assert s._recognizer.frames[0][0, 0].tolist() == [0, 0, 255]


@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize("webcam", [0, URL])
def test_a_webcam_silent_for_2_s_fails_the_skill(make, captures, clock, caplog, monkeypatch, webcam, blocked):
    assert hand_sign.JOIN_TIMEOUT_S == 3.0
    monkeypatch.setattr(hand_sign, "JOIN_TIMEOUT_S", 0.2)
    capture = captures(frames=[1], blocked=blocked)
    s = make(webcam=webcam)
    assert capture.drained.wait(5)
    s.control_step(0.1)
    assert len(s._recognizer.timestamps) == 1
    clock[0] += 1.9
    assert not reports(s.control_step(0.1))
    clock[0] += 0.2
    with pytest.raises(SkillFailed, match=f"no frame from webcam {hand_sign.source_name(webcam)} for 2 s"):
        s.control_step(0.1)
    started = time.perf_counter()
    s.teardown()
    assert time.perf_counter() - started < 2.0
    # A blocked capture is not released under its reader's read().
    assert bool(capture.released_by) is not blocked
    assert ("still blocked" in caplog.text) is blocked
    capture.unblock.set()
    wait_for(lambda: capture.released_by)
    assert len(capture.released_by) == 1


def test_a_webcam_may_take_10_s_to_give_its_first_frame(make, captures, clock):
    captures()
    s = make(webcam=0)
    s.control_step(0.1)
    clock[0] += 9.9
    assert not reports(s.control_step(0.1))
    clock[0] += 0.2
    with pytest.raises(SkillFailed, match="no frame from webcam 0 for 10 s"):
        s.control_step(0.1)


def test_a_silent_webcam_ends_a_running_skill_as_failed_with_a_warning(make, captures, caplog, monkeypatch):
    monkeypatch.setattr(hand_sign, "FIRST_FRAME_S", 0.2, raising=False)
    capture = captures()
    s = make(webcam=URL)
    s.teardown()
    capture.released_by.clear()
    statuses = []
    s.skills_status_buffer = SimpleNamespace(put=lambda **row: statuses.append(row["status"]))
    s.start()
    s.join(5)
    assert not s.is_alive()
    assert "hand_sign: no frame from webcam" in s.get_error()[1]
    assert [r for r in caplog.records if r.levelno == logging.WARNING and "no frame from webcam" in r.getMessage()]
    assert len(capture.released_by) == 1


@pytest.mark.parametrize("scheme", ["", "file://"])
def test_a_file_plays_at_its_own_pace_and_again_after_a_restart(make, tmp_path, scheme):
    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (64, 48))
    for i in range(10):
        writer.write(np.full((48, 64, 3), 20 * (i + 1), np.uint8))
    writer.release()
    s = make(webcam=scheme + path)
    for _ in range(2):
        started = time.perf_counter()
        seen = []
        while not seen or seen[-1] < 190:
            assert time.perf_counter() - started < 10
            frame = s._frame()
            if frame is not None:
                seen.append(int(frame.mean()))
            time.sleep(0.005)
        # Nine intervals of 50 ms; unpaced, the clip is over in a few ms.
        assert time.perf_counter() - started > 0.4
        assert seen == sorted(seen) and seen[0] < 190
        s.teardown()
        s.setup()


# ---- setup and config --------------------------------------------------------

def test_without_mediapipe_setup_fails_with_the_install_commands(conf, monkeypatch):
    monkeypatch.setitem(sys.modules, "mediapipe", None)
    s = HandSignSkill(params={"camera": "head_camera", "signs": "signs"})
    with pytest.raises(ImportError) as failure:
        s.setup()
    assert 'pip install --no-deps "mediapipe>=1.4,<2"' in str(failure.value)
    assert 'pip install "flatbuffers~=25.9"' in str(failure.value)
    s.teardown()


def test_an_unknown_recognizer_fails_setup(conf):
    conf("recognizer: nope\n")
    s = HandSignSkill(params={"camera": "head_camera", "signs": "signs"})
    with pytest.raises(ValueError, match="no recognizer 'nope'"):
        s.setup()
    s.teardown()


def test_the_recognizer_gets_its_own_block(make, monkeypatch):
    names = []
    monkeypatch.setattr(hand_sign, "load_recognizer", lambda name: names.append(name) or FakeRecognizer)
    assert make()._recognizer.cfg == {"direction_band_deg": 30}
    # A recognizer with nothing to configure needs no block.
    assert make(recognizer="other")._recognizer.cfg == {}
    assert names == ["mediapipe", "other"]


def test_the_defaults(conf):
    assert HandSignSkill.load_config() == {
        "execution_place": "robot", "frequency": 10.0, "image_field": "image", "webcam": None, "crop": None, "recognizer": "mediapipe", "mediapipe": {"direction_band_deg": 30},
        "stop_sign": "Open_Palm", "commands": {},
        "hold_s": 3.0, "seen_s": 1.0, "grace_s": 0.3, "release_s": 1.0, "cooldown_s": 3.0,
        "min_score": 0.6, "min_area": 0.01, "palm": {"frames": 3, "min_score": 0.4, "repeat_s": 0.5},
    }


def test_the_deployment_moves_the_skill_to_the_relay(conf, tmp_path, monkeypatch):
    params = {"camera": "head_camera", "signs": "signs"}
    assert HandSignSkill(params=params).execution_place is ExecutionPlace.ROBOT
    (tmp_path / "conf" / "deployment").mkdir()
    (tmp_path / "conf" / "deployment" / "desk.yaml").write_text("hand_sign_execution_place: server\n")
    monkeypatch.setenv("SOLARIAN_DEPLOYMENT", "desk")
    assert HandSignSkill(params=params).execution_place is ExecutionPlace.SERVER
    # As the relay builds it, and a caller that knows better.
    assert HandSignSkill(params=params, execution_place="robot").execution_place is ExecutionPlace.ROBOT


@pytest.mark.parametrize("text", ["execution_place: controller", "execution_place: relay", "execution_place: null",
                                  "execution_place: [robot]", "execution_place: ${deployment.missing}"])
def test_a_place_it_cannot_run_in_fails_setup_and_never_the_controller(conf, text):
    conf(text + "\n")
    skill = HandSignSkill(params={"camera": "head_camera", "signs": "signs"})
    assert skill.execution_place is ExecutionPlace.ROBOT
    with pytest.raises(Exception, match="execution_place|missing"):
        skill.setup()


@pytest.mark.parametrize("frequency", [0, -1, 0.9, float("nan"), float("inf"), None])
def test_a_frequency_that_never_looks_fails_setup(make, frequency):
    with pytest.raises(ValueError, match=f"frequency.*{frequency}"):
        make(frequency=frequency)


@pytest.mark.parametrize(("settings", "sign"), [
    ({"stop_sign": "open_palm"}, "open_palm"),
    ({"commands": {"Thumbs_Up": {"skill": "wave"}}}, "Thumbs_Up"),
])
def test_a_sign_the_recognizer_never_gives_fails_setup(make, monkeypatch, settings, sign):
    monkeypatch.setattr(mediapipe_recognizer, "make_recognizer", lambda *a, **k: SimpleNamespace(close=lambda: None))
    # FakeRecognizer declares no signs, so nothing is refused.
    make(**settings)
    monkeypatch.setattr(hand_sign, "load_recognizer", lambda name: mediapipe_recognizer.MediaPipeRecognizer)
    make(stop_sign="Open_Palm", commands={"Thumb_Up": STAND})  # overrides add up from one make to the next
    with pytest.raises(ValueError) as failure:
        make(**settings)
    assert repr(sign) in str(failure.value)
    assert ", ".join(sorted(mediapipe_recognizer.MediaPipeRecognizer.signs)) in str(failure.value)


# ---- what fits in the signs module's queue -----------------------------------

@pytest.fixture
def shared_queue():
    """``shared_queue(**kwargs)``: the kind of queue a robot gives its modules."""
    class SignsAction(ModuleAction):
        pass

    with SharedMemoryManager() as manager:
        yield lambda **kwargs: ModuleActionQueue(manager, SignsAction(), buffer_size=8, **kwargs)
    ModuleAction._active_subclass = None


def note(length):
    return {"Thumb_Up": {"skill": "say", "params": {"text": "x" * length}}}


def put_command(queue, commands):
    queue.put(ModuleAction(HandSignAction.REPORT, params={"kind": "command", "sign": "Thumb_Up", **commands["Thumb_Up"]}))


@pytest.mark.parametrize("limit", [512, 300])
def test_setup_accepts_what_the_queue_takes_and_nothing_larger(make, shared_queue, limit):
    queue = shared_queue() if limit == 512 else shared_queue(max_params_bytes=limit)
    longest = 0
    for length in range(limit - 120, limit):
        try:
            put_command(queue, note(length))
        except ValueError:
            break
        queue.get()
        longest = length
    assert limit - 120 < longest < limit - 1
    make(queue=queue, commands=note(longest))
    with pytest.raises(ValueError, match=f"Thumb_Up.*{limit + 1} bytes.*{limit}"):
        make(queue=queue, commands=note(longest + 1))


def test_setup_assumes_the_cores_limit_with_no_queue_at_hand(make):
    with pytest.raises(ValueError, match="Thumb_Up.*512"):
        make(commands=note(600))


@pytest.mark.parametrize("value", [
    datetime.date(2026, 1, 2),  # an unquoted date in the yaml
    10**30,
    {1: "one"},                 # packs, but the module's side cannot unpack it
])
def test_params_the_queue_cannot_carry_fail_setup(make, shared_queue, value):
    commands = {"Thumb_Up": {"skill": "say", "params": {"value": value}}}
    queue = shared_queue()
    with pytest.raises((TypeError, ValueError, OverflowError)):
        put_command(queue, commands)
        queue.get()
    with pytest.raises(ValueError, match="hand_sign: the params of Thumb_Up"):
        make(queue=queue, commands=commands)


def test_the_deployment_can_set_the_webcam(conf, tmp_path, monkeypatch):
    (tmp_path / "conf" / "deployment").mkdir()
    (tmp_path / "conf" / "deployment" / "desk.yaml").write_text("hand_sign_webcam: 1\n")
    monkeypatch.setenv("SOLARIAN_DEPLOYMENT", "desk")
    assert HandSignSkill.load_config()["webcam"] == 1


@pytest.fixture
def subclass(tmp_path, monkeypatch):
    """A HandSignSkill subclass in a module of its own folder, with ``yaml`` beside it if given."""
    def build(yaml=None, name="robot_signs", base="solarian_hand_signs.skill:HandSignSkill"):
        folder = tmp_path / name
        folder.mkdir()
        module, cls = base.split(":")
        (folder / f"{name}.py").write_text(f"from {module} import {cls} as Base\n\n\nclass RobotSigns(Base):\n    pass\n")
        if yaml is not None:
            (folder / "hand_sign.yaml").write_text(yaml)
        spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
        loaded = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, loaded)
        spec.loader.exec_module(loaded)
        return loaded.RobotSigns

    return build


def test_a_subclass_without_its_own_yaml_keeps_the_defaults(conf, subclass):
    assert subclass().load_config() == HandSignSkill.load_config()


def test_each_default_yaml_is_read_once(conf, monkeypatch):
    class SameFolder(HandSignSkill):
        pass

    # As a subclass in the same folder, or one that names its base's file.
    monkeypatch.setattr(SameFolder, "default_config_path", HandSignSkill.default_config_path)
    opened = []
    real_open = open
    monkeypatch.setattr("builtins.open", lambda path, *a, **k: opened.append(str(path)) or real_open(path, *a, **k))
    SameFolder.load_default_config()
    assert len([p for p in opened if p.endswith("hand_sign.yaml")]) == 1


def test_a_projects_sign_replaces_the_default_whole(conf, subclass):
    robot = subclass(
        "hold_s: 2.0\n"
        "commands:\n"
        "  Pointing_Up: {skill: walk, params: {forward_m: 0.3}}\n"
        "  Pointing_Down: {skill: walk, params: {forward_m: -0.3}}\n"
        "  Thumb_Left: {skill: walk, params: {turn_deg: 45}}\n"
        "  Thumb_Right: {skill: walk, params: {turn_deg: -45}}\n"
    )
    conf(
        "seen_s: 0.5\n"
        "palm: {frames: 5}\n"
        "commands:\n"
        "  Pointing_Up: {skill: walk, params: {lateral_m: 0.2}}\n"
        "  Pointing_Down: {skill: posture}\n"
        "  Thumb_Left: null\n"
    )
    cfg = robot.load_config()
    assert cfg["commands"] == {
        "Pointing_Up": {"skill": "walk", "params": {"lateral_m": 0.2}},
        "Pointing_Down": {"skill": "posture"},
        "Thumb_Right": {"skill": "walk", "params": {"turn_deg": -45}},
    }
    assert (cfg["hold_s"], cfg["seen_s"], cfg["grace_s"]) == (2.0, 0.5, 0.3)
    assert cfg["palm"] == {"frames": 5, "min_score": 0.4, "repeat_s": 0.5}


def test_a_subclass_of_a_subclass_edits_the_inherited_signs(conf, subclass):
    subclass("commands:\n  Thumb_Up: {skill: wave}\n  Thumb_Down: {skill: sit}\n", name="first_signs")
    second = subclass("commands:\n  Thumb_Up: null\n", name="second_signs", base="first_signs:RobotSigns")
    assert second.load_config()["commands"] == {"Thumb_Down": {"skill": "sit"}}


def test_an_empty_commands_key_maps_nothing_and_still_stops(conf, subclass, make):
    robot = subclass("commands:\n  Thumb_Up: {skill: wave}\n")
    conf("commands:\n#  Thumb_Up: {skill: move}\n")
    assert HandSignSkill.load_config()["commands"] == {}
    assert robot.load_config()["commands"] == {}
    s = make(robot)
    s._recognizer.hands = [PALM]
    assert [r["kind"] for _ in range(3) for r in reports(s.control_step(0.1))] == ["stop"]


def test_a_robots_own_yaml_can_empty_the_commands_it_inherits(conf, subclass):
    subclass("commands:\n  Thumb_Up: {skill: wave}\n", name="first_signs")
    second = subclass("commands:\n", name="second_signs", base="first_signs:RobotSigns")
    assert second.load_config()["commands"] == {}
    conf("commands:\n  Victory: {skill: sit}\n")
    assert second.load_config()["commands"] == {"Victory": {"skill": "sit"}}


def test_a_subclass_can_refuse_a_mapping(make):
    checked = []

    class Careful(HandSignSkill):
        @classmethod
        def check_commands(cls, commands):
            checked.append(commands)
            if any(c["skill"] == "backflip" for c in commands.values()):
                raise ValueError("no backflips")

    make(Careful, commands={"Victory": {"skill": "wave"}})
    assert checked == [{"Victory": {"skill": "wave", "params": {}}}]
    with pytest.raises(ValueError, match="no backflips"):
        make(Careful, commands={"Victory": {"skill": "backflip"}})


def test_a_subclass_can_swap_the_tracker(make, skill):
    class Picky(SignTracker):
        pass

    class Robot(HandSignSkill):
        tracker_class = Picky

    assert type(make(Robot).tracker) is Picky
    assert type(skill.tracker) is SignTracker is HandSignSkill.tracker_class


def test_the_package_exports(conf):
    from solarian_hand_signs import ASSETS, HandSignSkill, SignCommands, SignsModule
    from solarian_hand_signs.commands import SignCommands as commands_class
    from solarian_hand_signs.module import SignsModule as module_class

    assert ASSETS.is_dir()
    assert (HandSignSkill, SignCommands, SignsModule) == (hand_sign.HandSignSkill, commands_class, module_class)
    assert solarian_hand_signs.HandSignSkill.load_config()["commands"] == {}


def test_a_hung_skill_the_robot_gives_up_on_does_not_hold_its_loop(make):
    # The robot joins a skill it terminated for 1 s, from its control loop.
    sent = []
    s = make(queue=SimpleNamespace(put=sent.append, max_params_bytes=512))
    hung, release = threading.Event(), threading.Event()

    def hang(frame, ms):
        hung.set()
        release.wait()
        return []

    s.setup = lambda: None
    s.skills_status_buffer = SimpleNamespace(put=lambda **row: None)
    s._recognizer.recognize = hang
    s.start()
    try:
        assert hung.wait(5)
        s.request_stop()
        s.join(timeout=0.05)
        assert s.is_alive()
        s.terminate()
        start = time.monotonic()
        s.join(timeout=1.0)
        assert time.monotonic() - start < 0.5
        # Its step ends at last, beside the run that replaced it.
        release.set()
        HandSignSkill.__mro__[1].join(s, 5)
        assert not s.is_alive()
        assert sent == []
    finally:
        release.set()


def test_the_image_a_dead_camera_left_behind_is_not_a_new_frame(make):
    s = make()
    camera = s.observations["head_camera"]
    camera.stamp = 7
    s.setup()  # as a restart: the buffer still holds the image from before
    assert s._frame() is None
    camera.stamp = 7.1
    assert s._frame() is not None


@pytest.mark.parametrize("block", ["palm", "mediapipe"])
def test_a_block_with_every_line_commented_out_keeps_the_defaults(conf, block):
    conf(f"{block}:\n")
    assert HandSignSkill.load_config()[block] == HandSignSkill.load_default_config()[block]


@pytest.mark.parametrize(("frequency", "commands", "warns"), [
    (3, {"Thumb_Up": STAND}, True), (3, {}, False), (5, {"Thumb_Up": STAND}, False),
])
def test_a_frequency_too_low_to_hold_a_sign_warns(make, caplog, frequency, commands, warns):
    make(frequency=frequency, commands=commands)
    assert ("only the stop sign works" in caplog.text) is warns


def test_frames_that_keep_coming_too_slowly_warn_once(skill, caplog):
    for i in range(hand_sign.SLOW_FRAMES):
        skill._check_pace(0.4 * i)
    assert "too slowly" not in caplog.text
    for i in range(hand_sign.SLOW_FRAMES, 40):
        skill._check_pace(0.4 * i)
    assert caplog.text.count("too slowly") == 1


def test_one_gap_in_the_frames_does_not_warn(skill, caplog):
    for now in [0.0, 0.1, 5.0, 5.1, 9.0, 9.1]:
        skill._check_pace(now)
    assert "too slowly" not in caplog.text


# -- the crop


class Picture(Camera):
    """A camera whose frame is ``image``, new on every read."""

    def __init__(self, image):
        super().__init__()
        self.image = image

    def latest(self):
        self.reads += 1
        return {"image": SimpleNamespace(value=self.image, timestamp=self.reads)}


def gradient():
    """A 40x80 image whose every pixel is its own column and row."""
    rows, columns = np.mgrid[0:40, 0:80]
    return np.dstack([columns, rows, np.full((40, 80), 200)]).astype(np.uint8)


def test_the_whole_image_is_read_by_default(make):
    image = gradient()
    skill = make(camera=Picture(image))
    skill.control_step(0.1)
    assert np.array_equal(skill._recognizer.frames[-1], image)


def test_a_crop_is_all_the_recognizer_sees(make):
    skill = make(camera=Picture(gradient()), crop=[0.25, 0.0, 0.5])
    skill.control_step(0.1)
    seen = skill._recognizer.frames[-1]
    assert seen.shape == (20, 40, 3)
    assert seen[0, 0].tolist() == [20, 0, 200] and seen[-1, -1].tolist() == [59, 19, 200]
    # MediaPipe takes no view into a larger image.
    assert seen.flags.c_contiguous


def test_a_crop_can_be_taller_than_its_width(make):
    skill = make(camera=Picture(gradient()), crop=[0.25, 0.0, 0.5, 0.75])
    skill.control_step(0.1)
    seen = skill._recognizer.frames[-1]
    assert seen.shape == (30, 40, 3)
    assert seen[0, 0].tolist() == [20, 0, 200] and seen[-1, -1].tolist() == [59, 29, 200]


def test_min_area_stays_a_share_of_the_whole_image(make, clock):
    # A quarter of the image: a hand over 2% of the crop covers 0.5% of the image.
    skill = make(camera=Picture(gradient()), crop=[0.25, 0.0, 0.5], commands={"Thumb_Up": STAND}, hold_s=1.0,
                 min_area=0.01)
    seen = {}
    for area in (0.02, 0.05):
        lower_hands(skill, clock)
        skill._recognizer.hands = [Hand("Thumb_Up", 0.9, area)]
        seen[area] = []
        for _ in range(15):
            clock[0] += 0.1
            seen[area] += [r["kind"] for r in reports(skill.control_step(0.1))]
    assert "command" not in seen[0.02] and "command" in seen[0.05]


def test_a_palm_in_the_crop_stops(make):
    skill = make(camera=Picture(gradient()), crop=[0.25, 0.0, 0.5])
    skill._recognizer.hands = [PALM]
    kinds = [r["kind"] for _ in range(3) for r in reports(skill.control_step(0.1))]
    assert kinds == ["stop"]


def test_a_dark_crop_of_a_bright_image_is_not_seen(make):
    image = np.full((40, 80, 3), 200, np.uint8)
    image[:20, 20:60] = 0
    skill = make(camera=Picture(image), crop=[0.25, 0.0, 0.5])
    skill.control_step(0.1)
    assert skill._recognized_at is None


@pytest.mark.parametrize("crop", [
    [0.25, 0.0], [0.25, 0.0, 0.5, 0.5, 0.5], [0.25, 0.5, 0.5, 0.6], [0.6, 0.0, 0.5, 0.2], [0.0, 0.0, 0.5, 0.0], [0.6, 0.0, 0.5], [0.0, 0.6, 0.5], [-0.1, 0.0, 0.5], [0.0, 0.0, 0.0],
    [0.0, 0.0, 1.1], ["a", 0.0, 0.5], [float("nan"), 0.0, 0.5], 0.5, "0.5", {"left": 0.1},
])
def test_a_crop_outside_the_image_fails_setup(make, crop):
    with pytest.raises(ValueError, match="crop"):
        make(crop=crop)


@pytest.mark.parametrize("image", [np.full((1, 1, 3), 200, np.uint8), np.full((3, 5, 3), 200, np.uint8)])
def test_a_crop_of_a_tiny_image_is_never_empty(make, image):
    skill = make(camera=Picture(image), crop=[0.9, 0.9, 0.1])
    skill.control_step(0.1)
    assert skill._recognizer.frames[-1].size > 0


def test_a_project_can_set_a_crop_and_undo_a_robots(conf, subclass, make):
    robot = subclass("crop: [0.25, 0.0, 0.5]\n")
    assert list(robot.load_config()["crop"]) == [0.25, 0.0, 0.5]
    conf("crop: null\n")
    assert robot.load_config()["crop"] is None
    conf("crop: [0.0, 0.0, 1.0]\n")
    assert list(robot.load_config()["crop"]) == [0.0, 0.0, 1.0]
