"""The skill that watches a camera for hand signs.

The stop sign is reported at once. Any other sign in ``commands``
(hand_sign.yaml) counts only once held; see :mod:`solarian_hand_signs.tracker`.
Left and right are the image's, so frames must not be mirrored: OpenCV gives
them unmirrored, and only a preview window should mirror.

The skill only reports: each sign goes to the signs module as
:attr:`HandSignAction.REPORT`, which emits :attr:`HandSignEvent.HAND_SIGN`,
and the controller decides what to start, the stop included. It writes to no
other module: a robot-side thread putting on a moving module's queue would
race the robot loop, the queue's other writer.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import yaml
from solarian.core.action import Action, ActionType
from solarian.core.execution import ExecutionMode, ExecutionPlace
from solarian.core.skill import Skill
from solarian.utils.configs import invalid_yaml
from solarian.utils.shared_memory.action_queue import ModuleActionQueue

from solarian_hand_signs.action import HandSignAction
from solarian_hand_signs.recognizers.base import load_recognizer
from solarian_hand_signs.tracker import SignTracker, finite

logger = logging.getLogger(__name__)

#: Frames in a row the recognizer may fail before the skill gives up.
MAX_ERRORS = 20
#: s within which two frames' stamps mark the same frame: frames at 30 fps
#: are 33 ms apart, and a camera that stamps a frame now minus its age
#: restamps one read again within a few ms.
SAME_FRAME_S = 5e-3
#: s without a new frame after which the camera counts as silent.
SILENCE_S = 2.0
#: The brightness (0 to 255) that 1% of a frame has to pass to count as seen.
#: A covered webcam and a dark room gave 6 at most, hot pixels aside, and
#: MediaPipe finds no hand in a photo dimmed below about 30.
DARK = 12
#: What red, green and blue add to a pixel's brightness.
LUMA = (0.299, 0.587, 0.114)
#: s between the reports that tell the controller the skill works.
ALIVE_S = 0.5
#: s a webcam may take to give its first frame: reopening a slow one starts its warm-up over.
FIRST_FRAME_S = 10.0
#: s teardown waits for the webcam's reader, which may be stuck in a read.
JOIN_TIMEOUT_S = 3.0
#: OpenCV waits 30 s by default, and the core reports a skill failed, so that
#: the controller restarts it, only once its teardown returns.
OPEN_TIMEOUT_MS = 5000
READ_TIMEOUT_MS = 2000
#: s between reads of a source that gives nothing, so a closed one does not take a core.
RETRY_READ_S = 0.01


#: Frames in a row too far apart for a sign to be held before the skill warns.
SLOW_FRAMES = 10


def source_name(webcam: int | str) -> str:
    """``webcam`` for a message: of a URL only its scheme and host, since the rest may carry a password."""
    scheme, separator, rest = str(webcam).partition("://")
    if not separator or scheme == "file":
        return str(webcam)
    authority = re.split(r"[/?#]", rest, maxsplit=1)[0]
    # An "@" further on may close a password with an unescaped "/": then no part is known to be the host.
    host = "..." if "@" in rest[len(authority):] else authority.rpartition("@")[2]
    return f"{scheme}://{host}"


def check_place(place: Any) -> ExecutionPlace:
    """``place`` as an ExecutionPlace that is not the controller's; raises ValueError otherwise."""
    if place not in ("robot", "server"):
        raise ValueError(f"hand_sign: execution_place is robot or server (the relay); got {place!r}")
    return ExecutionPlace(place)


def check_crop(crop: Any) -> tuple[float, float, float, float] | None:
    """``crop`` as (left, top, width, height), shares of the image, or None for all of it; raises ValueError otherwise.

    With three numbers, the third is both the width and the height.
    """
    if crop is None:
        return None
    if isinstance(crop, (str, bytes, dict)) or not hasattr(crop, "__len__") or len(crop) not in (3, 4):
        raise ValueError(f"hand_sign: crop is [left, top, size] or [left, top, width, height], shares of the image; got {crop!r}")
    left, top, width, *rest = (finite("crop", value) for value in crop)
    height = rest[0] if rest else width
    # A hair over 1, so that 0.7 and 0.3 fit whatever the rounding.
    if min(left, top) < 0 or min(width, height) <= 0 or max(left + width, top + height) > 1 + 1e-9:
        raise ValueError(f"hand_sign: crop has to lie inside the image, 0 to 1; got {list(crop)}")
    return left, top, width, height


def cropped(frame: np.ndarray, crop: tuple[float, float, float, float]) -> np.ndarray:
    """The part of ``frame`` that ``crop`` names, of one pixel at least, as an array of its own."""
    left, top, across, down = crop
    height, width = frame.shape[:2]
    rows, columns = max(1, round(down * height)), max(1, round(across * width))
    y, x = min(round(top * height), height - rows), min(round(left * width), width - columns)
    return np.ascontiguousarray(frame[y:y + rows, x:x + columns])


class WebcamReader:
    """Reads an open ``cv2.VideoCapture`` on its own thread and keeps only the newest frame.

    A stream read slower than it plays falls ever further behind, and a
    ``read()`` may never return: neither may hold up the skill. Only the
    thread touches ``capture``, so it is the one that releases it. ``period``
    is the s between reads; 0 for a source that paces itself.
    """

    def __init__(self, capture, name: str, period: float = 0.0):
        self._capture = capture
        #: The source, for messages.
        self.name = name
        self._period = period
        self._lock = threading.Lock()
        self._newest = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="HandSignWebcam", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            next_at = time.perf_counter()
            while not self._stop.is_set():
                ok, frame = self._capture.read()
                if not ok:
                    self._stop.wait(RETRY_READ_S)
                    continue
                with self._lock:
                    self._newest = frame
                if self._period:
                    # From now when late, or a pause would be caught up in a burst.
                    next_at = max(next_at + self._period, time.perf_counter())
                    self._stop.wait(next_at - time.perf_counter())
        finally:
            self._capture.release()

    def read(self) -> tuple[bool, Any]:
        """As ``cv2.VideoCapture.read``, but at once: the newest BGR frame, given out once."""
        with self._lock:
            frame, self._newest = self._newest, None
        return frame is not None, frame

    def release(self) -> None:
        """End the thread, or leave it behind if its read does not return in time."""
        self._stop.set()
        self._thread.join(JOIN_TIMEOUT_S)
        if self._thread.is_alive():
            logger.warning("hand_sign: webcam %s is still blocked in a read; leaving its reader behind", self.name)


class HandSignSkill(Skill):
    """Watch ``params["camera"]``'s image for hand signs and report them to ``params["signs"]``.

    It runs until stopped, on the robot or, with ``execution_place: server``
    in hand_sign.yaml, on the relay. It claims no module, so it never preempts
    a motion nor is preempted by one. With ``webcam`` set in hand_sign.yaml it
    reads that source itself instead.

    A robot's subclass may ship its own hand_sign.yaml, with only what it
    changes, swap :attr:`tracker_class` and refuse mappings in
    :meth:`check_commands`.
    """

    execution_place = ExecutionPlace.ROBOT
    execution_mode = ExecutionMode.THREAD
    ends_by_itself = False
    config_name = "hand_sign"
    config_filename = "hand_sign.yaml"

    #: Built with the whole resolved config.
    tracker_class = SignTracker

    # Defaults for a teardown after a setup that failed early.
    _recognizer = None
    _webcam = None
    #: When the last new frame came, or the first look for one; None before it.
    _frame_seen_at: float | None = None
    _silence_warned = False
    _had_frame = False
    #: When the skill took its first step, and last recognized a frame; None before it.
    _started_at: float | None = None
    _recognized_at: float | None = None
    _next_alive = 0.0
    _ending = False
    _given_up = False

    def __init__(self, *args, execution_place: ExecutionPlace | str | None = None, **kwargs):
        if execution_place is None:
            # The controller reads it here to know where to send the start.
            # What is wrong with the yaml is for setup to say: raised here, it
            # would end the controller, which starts this skill from its loop.
            try:
                execution_place = check_place(self.load_config()["execution_place"])
            except Exception as error:  # noqa: BLE001
                logger.warning("hand_sign: cannot tell where to run (%s); starting on the %s", error,
                               type(self).execution_place.value)
        super().__init__(*args, execution_place=execution_place, **kwargs)

    @classmethod
    def check_commands(cls, commands: dict[str, dict]) -> None:
        """Raise ValueError to refuse a mapping; ``commands`` maps each sign to its ``skill`` and ``params``."""

    @classmethod
    def load_default_config(cls) -> dict[str, Any]:
        """The yaml beside each class, base first, so a subclass in another package inherits these defaults."""
        merged: dict[str, Any] = {}
        read = set()
        for klass in reversed(cls.__mro__):
            path = klass.default_config_path() if issubclass(klass, HandSignSkill) else None
            if path is None or path in read:
                continue
            read.add(path)
            with open(path) as f:
                try:
                    defaults = yaml.safe_load(f)
                except yaml.YAMLError as exc:
                    raise invalid_yaml(path, exc) from None
            merged = cls._deep_merge(merged, defaults or {})
        return merged

    @staticmethod
    def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
        """As the core's, but each sign in ``override`` replaces the base's whole, and a null one removes it.

        Merged key by key, a sign remapped from ``{pose: home}`` to ``{height: 0.2}``
        would keep both params. A null ``commands``, what is left once every
        entry is commented out, maps nothing. Any other block left null keeps
        the base's.
        """
        override = {key: value for key, value in (override or {}).items()
                    if value is not None or key == "commands" or not isinstance((base or {}).get(key), dict)}
        merged = Skill._deep_merge(base, override)
        old, new = (base or {}).get("commands"), (override or {}).get("commands")
        if "commands" in merged and merged["commands"] is None:
            merged["commands"] = {}
        elif isinstance(old, dict) and isinstance(new, dict):
            merged["commands"] = {sign: command for sign, command in {**old, **new}.items() if command is not None}
        return merged

    def setup(self):
        cfg = self.load_config()
        check_place(cfg["execution_place"])
        self.frequency = finite("frequency", cfg["frequency"])
        # Slower, its sign of life would come too late for SignCommands.
        if self.frequency < 1:
            raise ValueError(f"hand_sign: frequency is at least 1; got {cfg['frequency']!r}")
        self._image_field = cfg["image_field"]
        self._crop = check_crop(cfg["crop"])
        self.tracker = self.tracker_class(cfg)
        # A restart, which Space also causes, may find the sign that already commanded still up.
        self.tracker.require_release()
        self.check_commands(self.tracker.commands)
        self._check_reports_fit()
        # The buffer keeps the last image of a camera that died: only a later one is new.
        image = self._camera_image() if cfg["webcam"] is None else None
        self._last_frame_at = None if image is None else image.timestamp
        self._last_ms = -1
        self._errors = 0
        self._slow_warned = False
        self._next_progress = 0.0
        self._next_alive = 0.0
        self._started_at = None
        self._recognized_at = None
        self._frame_seen_at = None
        self._silence_warned = False
        self._had_frame = False
        self._recognizer = load_recognizer(cfg["recognizer"])(cfg.get(cfg["recognizer"]) or {})
        signs = self._recognizer.signs
        self._previous_at = None
        self._slow_frames = 0
        if self.tracker.commands and 1 / self.frequency > self.tracker.grace_s:
            self._warn_slow(f"frequency is {self.frequency:g}")
        if signs is not None:
            for sign in (self.tracker.stop_sign, *self.tracker.commands):
                if sign not in signs:
                    raise ValueError(f"hand_sign: the recognizer '{cfg['recognizer']}' never gives the sign {sign!r}; "
                                     f"it gives {', '.join(sorted(signs))}")
        if cfg["webcam"] is not None:
            self._webcam = self._open_webcam(cfg["webcam"])

    def _warn_slow(self, why: str) -> None:
        logger.warning("hand_sign: %s, and frames more than grace_s (%g s) apart break a held sign: only the stop "
                       "sign works. Raise grace_s or look at frames faster", why, self.tracker.grace_s)

    def _check_pace(self, now: float) -> None:
        """Warn, once per run, when frames keep coming too far apart for any mapped sign to be held."""
        previous, self._previous_at = self._previous_at, now
        slow = previous is not None and now - previous > self.tracker.grace_s
        self._slow_frames = self._slow_frames + 1 if slow else 0
        if self._slow_frames == SLOW_FRAMES and self.tracker.commands and not self._slow_warned:
            self._slow_warned = True
            self._warn_slow(f"the last {SLOW_FRAMES} frames came too slowly")

    def _check_reports_fit(self) -> None:
        """Raise ValueError for a mapping the signs module's queue cannot carry: its put would end the skill mid-run."""
        # With no queue at hand, the core's default size.
        queue = self.action_queues.get(self.params["signs"]) or ModuleActionQueue.local()
        for sign, command in self.tracker.commands.items():
            # As the queue packs an action's params, and the module unpacks them.
            # "command" is the longest kind that carries the mapping.
            try:
                payload = msgpack.packb({"kind": "command", "sign": sign, **command}, use_bin_type=True)
                msgpack.unpackb(payload, raw=False)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"hand_sign: the params of {sign} cannot be sent to the controller: "
                                 f"{error}") from error
            if len(payload) > queue.max_params_bytes:
                raise ValueError(f"hand_sign: the mapping of {sign} is too large to report: {len(payload)} bytes, "
                                 f"and the queue takes {queue.max_params_bytes}")

    def _open_webcam(self, webcam: int | str) -> WebcamReader:
        # bool is an int: `webcam: false` would open camera 0.
        if isinstance(webcam, bool) or not isinstance(webcam, (int, str)):
            raise ValueError(f"hand_sign: webcam is a camera index, a URL or a file; got {webcam!r}")
        import cv2

        period = 0.0
        if isinstance(webcam, int) or webcam.isdecimal():
            capture = cv2.VideoCapture(int(webcam))
        else:
            capture = cv2.VideoCapture(webcam, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS,
            ])
            local = webcam.removeprefix("file://")
            if "://" not in local and Path(local).is_file():
                # A file is read as fast as it decodes: held signs would last no time.
                fps = capture.get(cv2.CAP_PROP_FPS)
                period = 1.0 / fps if math.isfinite(fps) and fps > 0 else 1.0 / 30.0
        name = source_name(webcam)
        if not capture.isOpened():
            self.fail(f"hand_sign: cannot open webcam {name}")
        return WebcamReader(capture, name, period)

    def request_stop(self):
        # `stopped` stays False while the thread lives, and a stuck one lives on.
        self._ending = True
        super().request_stop()

    def terminate(self):
        super().terminate()
        self._given_up = True

    def join(self, timeout=None):
        # The robot joins a skill it gave up on from its control loop, and a
        # thread stuck in a library would hold every module up.
        if not self._given_up:
            super().join(timeout)

    def teardown(self):
        webcam, self._webcam = self._webcam, None
        recognizer, self._recognizer = self._recognizer, None
        if webcam is not None:
            webcam.release()
        if recognizer is not None:
            recognizer.close()

    def _camera_image(self):
        """The camera's newest image, new or not, or None without an observation; fails if it lacks the field."""
        buffer = self.observations.get(self.params["camera"])
        obs = None if buffer is None else buffer.latest()
        if obs is None:
            return None
        image = obs.get(self._image_field)
        if image is None:
            fields = ", ".join(sorted(name for name, _ in obs.items())) or "none"
            self.fail(f"hand_sign: the observation of camera '{self.params['camera']}' has no field "
                      f"'{self._image_field}', which image_field names in hand_sign.yaml; its fields: {fields}")
        return image

    def _frame(self):
        """The newest RGB frame not yet seen, or None."""
        now = time.monotonic()
        if self._frame_seen_at is None:
            self._frame_seen_at = now
        frame = None
        if self._webcam is not None:
            ok, bgr = self._webcam.read()
            if ok:
                import cv2

                frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            image = self._camera_image()
            if image is not None:
                # A camera that stamps a frame by its capture (now minus its age)
                # gives the same frame read twice stamps a little apart.
                if self._last_frame_at is None or abs(image.timestamp - self._last_frame_at) >= SAME_FRAME_S:
                    self._last_frame_at = image.timestamp
                    frame = image.value
        if frame is not None:
            self._frame_seen_at = now
            self._had_frame = True
            self._silence_warned = False
        elif self._webcam is not None:
            limit = SILENCE_S if self._had_frame else FIRST_FRAME_S
            if now - self._frame_seen_at >= limit:
                # Failing is what has the controller reopen it.
                self.fail(f"hand_sign: no frame from webcam {self._webcam.name} for {limit:g} s; "
                          "the stop sign does not work")
        elif now - self._frame_seen_at >= SILENCE_S:
            # A restart cannot repair a module, and robots start their camera after their skills.
            if not self._silence_warned:
                self._silence_warned = True
                logger.warning("hand_sign: no new frame from '%s' for %g s; the stop sign does not work",
                               self.params["camera"], SILENCE_S)
        return frame

    def control_step(self, dt):
        if self._started_at is None:
            self._started_at = time.monotonic()
        reports = self._reports()
        # Last: nothing goes ahead of a stop or a command.
        now = time.monotonic()
        seeing = now - (self._started_at if self._recognized_at is None else self._recognized_at) < SILENCE_S
        # Not before the first frame, unless that one is late. Nor once told to
        # stop: a step that was stuck may end beside the run that replaced this one.
        if not self._ending and now >= self._next_alive and (self._recognized_at is not None or not seeing):
            reports.append({"kind": "alive", "seeing": seeing})
            self._next_alive = now + ALIVE_S
        return [
            Action(
                action_type=ActionType.MODULE_ACTION,
                data={self.params["signs"]: {"action_type": HandSignAction.REPORT, "data": {}, "params": report}},
            )
            for report in reports
        ] or None

    def _reports(self) -> list[dict[str, Any]]:
        """What the newest frame has to say, if there is a new one."""
        frame = self._frame()
        if frame is None:
            return []
        share = 1.0
        if self._crop is not None:
            whole = frame.size
            frame = cropped(frame, self._crop)
            share = frame.size / whole
        # A recognizer is promised timestamps that only go up.
        self._last_ms = max(int(time.monotonic() * 1000), self._last_ms + 1)
        try:
            hands = self._recognizer.recognize(frame, self._last_ms)
        except Exception as error:  # noqa: BLE001 - one bad frame must not end the stop sign
            self._errors += 1
            if self._errors == 1:
                logger.warning("hand_sign: the recognizer failed on a frame (%s); skipping it", error)
            if self._errors >= MAX_ERRORS:
                self.fail(f"hand_sign: the recognizer failed on {self._errors} frames in a row ({error})")
            return []
        self._errors = 0
        if share != 1.0:
            # min_area is a share of the whole image, whatever part of it is read.
            hands = [replace(hand, area=hand.area * share) for hand in hands]
        now = time.monotonic()
        # Too dark: a covered lens, a dark room, or the black a camera module
        # gives while its stream is down. Every 8th pixel is enough to tell.
        if hands or np.percentile(frame[::8, ::8] @ LUMA, 99) > DARK:
            self._recognized_at = now
            reports = self.tracker.update(hands, now)
        else:
            self.tracker.blind_frame(now)
            reports = []
        self._check_pace(now)
        # Never queue progress ahead of a stop or a command.
        if self._webcam is not None and not reports and now >= self._next_progress:
            reports.append({"kind": "progress", "status": self.tracker.progress(hands, now)})
            self._next_progress = now + 0.25
        if self._ending:
            # Told to stop while it recognized this frame: only a stop sign still goes out.
            reports = [report for report in reports if report["kind"] == "stop"]
        for report in reports:
            if report["kind"] != "progress":
                logger.info("Hand sign: %s", report)
        return reports
