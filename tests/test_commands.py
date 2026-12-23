import logging
import re
import time
from types import SimpleNamespace

import pytest
from solarian.core import Controller, clock_sync
from solarian.core.action import ModuleAction
from solarian.core.event import Event, collect_event_handlers
from solarian.core.skill import SkillStatus, Tool

from solarian_hand_signs import commands
from solarian_hand_signs.action import HandSignAction
from solarian_hand_signs.commands import SignCommands
from solarian_hand_signs.event import HandSignEvent
from solarian_hand_signs.module import SignsModule
from solarian_hand_signs.skill import FIRST_FRAME_S

POSTURE = {"skill": "posture", "params": {"posture": "stand_up"}}
WALK = {"skill": "walk", "params": {"forward_m": 0.3}}


def skill(name):
    """A stand-in skill class: the mixin reads nothing but its registry name."""
    return SimpleNamespace(registry_name=lambda: name)


class FakeBase:
    """The core Controller's side of the contract, recorded."""

    def __init__(self):
        # Tool names differ from registry names, as they do in real projects.
        self.tools = {
            "hand_sign": Tool(skill("HandSignSkill"), {"camera": "camera", "signs": "signs"}),
            "posture": Tool(skill("PostureSkill")),
            "walk": Tool(skill("WalkSkill")),
        }
        self.running_skills = {}
        self.started, self.stopped, self.took_over = [], [], []
        self.calls = []

    def start_tool(self, name, **params):
        registry_name = self.tools[name].skill.registry_name()
        self._operator_took_over(f"started {registry_name}")
        self.started.append((name, params))
        # A remote skill too is listed before its setup has run.
        self.running_skills[registry_name] = SimpleNamespace(name=registry_name)
        return registry_name

    def stop_skill(self, name, reason="", status=SkillStatus.STOPPED):
        self.calls.append("stop_skill")
        self.stopped.append((name, reason))
        self.running_skills.pop(name, None)

    def _operator_took_over(self, description):
        self.calls.append("took_over")
        self.took_over.append(description)


class FakeController(SignCommands, FakeBase):
    pass


@pytest.fixture
def c():
    return FakeController()


def send(c, kind, sign="Thumb_Up", source="signs", age=0.0, **data):
    if kind in ("seen", "command"):
        data = {**POSTURE, **data}
    if kind != "progress":
        data["sign"] = sign
    c.obey_hand_sign(
        Event(HandSignEvent.HAND_SIGN, source=source, data={"kind": kind, **data}, timestamp=time.time() - age)
    )


def warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def test_the_core_collects_the_handler():
    class C(SignCommands, Controller):
        pass

    assert collect_event_handlers(C.__new__(C))[int(HandSignEvent.HAND_SIGN)] == ["obey_hand_sign"]


def test_the_mixin_has_no_init_and_its_state_is_immutable():
    assert "__init__" not in vars(SignCommands)
    assert not [n for n, v in vars(SignCommands).items() if isinstance(v, (list, dict, set)) and not n.startswith("__")]


def test_a_command_starts_its_tool_with_its_params(c, caplog):
    caplog.set_level("INFO")
    send(c, "seen", "Pointing_Up", **WALK)
    assert c.started == []
    send(c, "command", "Pointing_Up", **WALK)
    assert c.started == [("walk", {"forward_m": 0.3})]
    assert [r.getMessage() for r in caplog.records] == [
        "Hand sign: Pointing_Up seen; keep holding it for walk",
        "Hand sign: Pointing_Up, walk",
    ]


def test_a_stop_stops_every_skill_but_the_hand_sign_one_and_tells_the_agent(c):
    c.start_tool("hand_sign")
    c.start_tool("walk")
    # Robot-side: only its record is here, under its registry name.
    c.running_skills["RobotSidePolicy"] = SimpleNamespace(name="RobotSidePolicy")
    c.took_over.clear()
    c.calls.clear()
    send(c, "stop", "Open_Palm")
    assert [name for name, _ in c.stopped] == ["WalkSkill", "RobotSidePolicy"]
    assert all(reason for _, reason in c.stopped)
    assert list(c.running_skills) == ["HandSignSkill"]
    assert c.took_over == ["stopped the robot with a hand sign"]
    # First, so the agent cannot answer a skill's end by starting another.
    assert c.calls[0] == "took_over"


def test_a_skill_that_fails_to_stop_does_not_keep_the_others_running(c, caplog):
    c.start_tool("posture")
    c.start_tool("walk")
    c.running_skills["RobotSidePolicy"] = SimpleNamespace(name="RobotSidePolicy")
    stop_skill = c.stop_skill

    def fail_on_the_first(name, reason=""):
        if name == "PostureSkill":
            raise RuntimeError("teardown failed")
        stop_skill(name, reason=reason)

    c.stop_skill = fail_on_the_first
    send(c, "stop", "Open_Palm")
    assert [name for name, _ in c.stopped] == ["WalkSkill", "RobotSidePolicy"]
    (warning,) = warnings(caplog)
    assert "PostureSkill" in warning
    assert "teardown failed" in caplog.text


def test_a_failed_notification_does_not_prevent_the_stops(c, caplog):
    c.start_tool("walk")

    def fail(description):
        raise RuntimeError("agent hook failed")

    c._operator_took_over = fail
    send(c, "stop", "Open_Palm")
    assert [name for name, _ in c.stopped] == ["WalkSkill"]
    assert len(warnings(caplog)) == 1
    assert "agent hook failed" in caplog.text


@pytest.mark.parametrize("how", [{"age": 60.0}, {"age": -60.0}, {"source": "other"}, {"source": ""}])
def test_a_stop_is_obeyed_stale_busy_and_from_any_source(c, how):
    c.hand_sign_busy = lambda event: True
    c.start_tool("walk")
    send(c, "stop", "Open_Palm", **how)
    assert [name for name, _ in c.stopped] == ["WalkSkill"]


@pytest.mark.parametrize("age", [0.9, 60.0, -1.0])
def test_a_stale_command_is_ignored_and_logged(c, caplog, age):
    caplog.set_level("INFO")
    send(c, "command", age=age)
    assert c.started == []
    # Its age is what shows that the clocks differ: negative, or of many seconds.
    (message,) = [r.getMessage() for r in caplog.records]
    said, logged = re.fullmatch(r"(.*) \((-?[\d.]+) s old\)", message).groups()
    assert said == "Hand sign Thumb_Up ignored: busy, disabled or stale"
    assert float(logged) == pytest.approx(age, abs=0.3)


def test_the_accepted_age_is_a_setting(c):
    c.hand_sign_max_age_s = 5.0
    send(c, "command", age=2.0)
    assert len(c.started) == 1


@pytest.fixture
def from_robot(monkeypatch):
    """Hand the controller a sign the robot's signs module sent ``late`` s ago.

    ``robot`` and ``controller`` say how many s ahead of the relay's clock each
    computer's own is, and ``synced`` which of them Solarian synced to it.
    """
    relay_now = 1000.0

    def on(name, ahead, synced):
        monkeypatch.setattr(time, "time", lambda: relay_now + ahead)
        if name in synced:
            clock_sync.set_offset(-ahead)
        else:
            clock_sync.reset_offset()

    def deliver(c, kind, late=0.02, robot=0.0, controller=0.0, synced=("robot", "controller")):
        nonlocal relay_now
        on("robot", robot, synced)
        sent = []
        module = SignsModule.__new__(SignsModule)
        # As the core's emit, which stamps the robot's own clock.
        module.emit = lambda event_type, **data: sent.append(
            Event(int(event_type), source="signs", data=data, timestamp=time.time()))
        report = {"kind": kind, "sign": "Thumb_Up", **POSTURE}
        module._handle_report(ModuleAction(action_type=HandSignAction.REPORT, params=report), 0.0)
        relay_now += late
        on("controller", controller, synced)
        c.obey_hand_sign(Event.from_wire(sent[0].to_wire()))

    yield deliver
    clock_sync.reset_offset()


#: s ahead of the relay's clock: the robot's own, and the controller's.
CLOCKS = [(0.1, 0.0), (0.3, 0.0), (5.0, 0.0), (-1.0, 0.0), (0.0, 5.0), (3.0, -4.0)]


@pytest.mark.parametrize(("robot", "controller"), CLOCKS)
def test_a_sign_is_obeyed_however_far_apart_the_two_clocks_are(c, from_robot, robot, controller):
    from_robot(c, "seen", robot=robot, controller=controller)
    from_robot(c, "command", robot=robot, controller=controller)
    assert c.started == [("posture", {"posture": "stand_up"})]


@pytest.mark.parametrize(("robot", "controller"), CLOCKS)
def test_a_late_sign_is_refused_however_far_apart_the_two_clocks_are(c, from_robot, robot, controller):
    from_robot(c, "command", late=0.9, robot=robot, controller=controller)
    assert c.started == []


@pytest.mark.parametrize("synced", [(), ("robot",), ("controller",)])
def test_unless_both_are_synced_each_computers_own_clock_counts(c, from_robot, synced):
    # Their own clocks agree; the relay's, which one of them may know, is a minute off.
    from_robot(c, "command", robot=60.0, controller=60.0, synced=synced)
    assert len(c.started) == 1
    from_robot(c, "command", late=0.9, robot=60.0, controller=60.0, synced=synced)
    assert len(c.started) == 1


def test_a_stale_seen_blocks_its_sign(c, caplog):
    caplog.set_level("INFO")
    send(c, "seen", age=2.0)
    assert caplog.records == []
    send(c, "command")
    assert c.started == []
    assert "Hand sign Thumb_Up ignored: busy, disabled or stale" in caplog.text
    send(c, "seen")
    send(c, "command")
    assert len(c.started) == 1


def test_busy_vetoes_a_command(c):
    asked = []
    c.hand_sign_busy = lambda event: asked.append(event) or True
    send(c, "command")
    assert c.started == []
    assert asked[0].data["skill"] == "posture"


def test_a_sign_first_seen_while_busy_does_not_fire_when_free(c):
    c.hand_sign_busy = lambda event: True
    send(c, "seen")
    c.hand_sign_busy = lambda event: False
    send(c, "command")
    assert c.started == []


def test_a_blocked_sign_does_not_block_another_for_the_same_tool(c):
    c.hand_sign_busy = lambda event: True
    send(c, "seen", "Thumb_Up")
    c.hand_sign_busy = lambda event: False
    send(c, "command", "Victory")
    assert len(c.started) == 1


def test_signs_come_from_the_module_the_tool_names(c, caplog):
    c.tools["hand_sign"] = Tool(skill("HandSignSkill"), {"signs": "gestures"})
    send(c, "command", source="gestures")
    assert len(c.started) == 1
    send(c, "seen", source="signs")
    send(c, "command", source="signs")
    assert len(c.started) == 1
    (warning,) = warnings(caplog)
    assert "signs" in warning and "gestures" in warning


def test_an_unknown_kind_does_nothing(c, caplog):
    caplog.set_level("INFO")
    send(c, "other", source="elsewhere")
    assert c.started == c.stopped == caplog.records == []


def test_a_tool_that_fails_to_start_is_logged_and_the_next_sign_works(c, caplog):
    send(c, "command", "Victory", skill="missing", params={})
    (warning,) = warnings(caplog)
    assert "Victory" in warning and "missing" in warning
    send(c, "command")
    assert c.started == [("posture", {"posture": "stand_up"})]


def test_progress_reaches_its_hook(c):
    seen = []
    c.on_hand_sign_progress = seen.append
    # From any source, at any age: it only draws a status line.
    send(c, "progress", status="Thumb_Up 40%", source="other", age=9.0)
    assert seen == ["Thumb_Up 40%"]
    assert c.started == c.stopped == []


def test_hooks_can_be_overridden():
    calls = []

    class Robot(FakeController):
        def hand_sign_busy(self, event):
            return event.data["skill"] == "walk"

        def on_hand_sign_stop(self, event):
            calls.append(("stop", event.data["sign"]))

        def start_hand_sign(self, sign, skill, params):
            calls.append((sign, skill, params))

    c = Robot()
    c.start_tool("walk")
    send(c, "stop", "Open_Palm")
    send(c, "command", "Pointing_Up", **WALK)
    send(c, "command")
    assert calls == [("stop", "Open_Palm"), ("Thumb_Up", "posture", {"posture": "stand_up"})]
    assert c.stopped == []


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(commands.time, "monotonic", lambda: now[0])
    return now


def test_watch_waits_longer_after_each_failed_start(c, clock, caplog):
    starts = []
    for _ in range(1400):  # 140 s of ticks
        before = len(c.started)
        c.watch_hand_signs()
        if len(c.started) > before:
            starts.append(clock[0])
            if len(starts) == 1:
                assert warnings(caplog) == []
        elif starts and clock[0] - starts[-1] > 0.45:
            # Its setup failed: the record leaves a few ticks after the start.
            c.running_skills.pop("HandSignSkill", None)
        clock[0] += 0.1
    waits = [b - a for a, b in zip(starts, starts[1:])]
    assert waits == pytest.approx([2, 4, 8, 16, 30, 30, 30], abs=0.15)
    restarts = [w for w in warnings(caplog) if not w.startswith("The stop sign does not work")]
    assert set(restarts) == {"The hand-sign skill is not running (the stop sign does not work): restarting it"}
    assert len(restarts) == len(waits)


def test_stopping_the_skill_on_purpose_is_not_a_failed_start(c, clock, caplog):
    # Space stops every skill, this one too: the stop sign has to come back at once each time.
    c.watch_hand_signs()
    for n in range(2, 7):
        clock[0] += 3
        c.watch_hand_signs()
        c.stop_skill("HandSignSkill", reason="space")
        c.watch_hand_signs()
        assert len(c.started) == n
    assert len(warnings(caplog)) == 5
    # One that ends by itself still waits.
    c.stop_skill("HandSignSkill", status=SkillStatus.FAILED)
    c.watch_hand_signs()
    assert len(c.started) == 6


def test_a_webcam_that_never_gives_a_frame_still_backs_off(c, clock):
    starts = []
    for _ in range(600):
        n = len(c.started)
        c.watch_hand_signs()
        if len(c.started) > n:
            starts.append(clock[0])
        elif c.running_skills and clock[0] - starts[-1] > FIRST_FRAME_S:
            c.stop_skill("HandSignSkill", status=SkillStatus.FAILED)
        clock[0] += 0.5
    assert max(b - a for a, b in zip(starts, starts[1:])) >= c.hand_sign_retry_max_s


def test_a_stop_works_on_a_controller_without_the_hand_sign_tool(c):
    del c.tools["hand_sign"]
    c.start_tool("walk")
    c.start_tool("posture")
    c.stop_skill("WalkSkill", reason="space")
    send(c, "stop", "Open_Palm")
    assert [name for name, _ in c.stopped] == ["WalkSkill", "PostureSkill"]


def test_the_wait_resets_once_the_skill_has_settled(c, clock):
    def fail_and_count():
        c.running_skills.clear()
        n = len(c.started)
        c.watch_hand_signs()
        return len(c.started) - n

    c.watch_hand_signs()
    clock[0] += 2
    assert fail_and_count() == 1  # the next wait is 4
    c.watch_hand_signs()
    clock[0] += 20
    c.watch_hand_signs()  # up for 20 s
    assert fail_and_count() == 1  # its wait is long over
    clock[0] += 1.9
    assert fail_and_count() == 0
    clock[0] += 0.2
    assert fail_and_count() == 1


def test_short_runs_do_not_add_up_to_a_settled_one(c, clock):
    starts = []
    for _ in range(4):
        n = len(c.started)
        while len(c.started) == n:
            c.watch_hand_signs()
            clock[0] += 0.1
        starts.append(clock[0])
        for _ in range(10):
            c.watch_hand_signs()
            clock[0] += 0.1
        c.running_skills.clear()
    assert [b - a for a, b in zip(starts, starts[1:])] == pytest.approx([2, 4, 8], abs=0.15)


def test_now_too_starts_at_once(c, clock):
    c.watch_hand_signs()
    c.watch_hand_signs(now_too=True)
    assert len(c.started) == 1  # it runs
    c.running_skills.clear()
    c.watch_hand_signs()
    assert len(c.started) == 1
    c.watch_hand_signs(now_too=True)
    assert len(c.started) == 2


def test_the_settings_are_never_assigned(c, clock):
    for _ in range(3):
        c.watch_hand_signs()
        c.running_skills.clear()
        clock[0] += 60
    settings = {"hand_sign_tool", "hand_sign_max_age_s", "hand_sign_retry_s", "hand_sign_retry_max_s",
                "hand_sign_settled_s"}
    assert not settings & set(vars(c))


def test_automatic_starts_do_not_pause_the_agent(c, clock):
    c.watch_hand_signs()
    assert c.started == [("hand_sign", {})] and c.took_over == []
    send(c, "command")
    assert c.took_over == ["started PostureSkill"]


def test_a_failed_automatic_start_leaves_the_agent_hook_working(c, clock):
    def refuse(name, **params):
        raise ValueError("refused")

    c.start_tool = refuse
    with pytest.raises(ValueError):
        c.watch_hand_signs()
    c._operator_took_over("pressed a key")
    assert c.took_over == ["pressed a key"]


class CountsLosses(SignCommands):
    def __init__(self):
        super().__init__()
        self.lost, self.back = [], 0

    def on_hand_signs_lost(self, reason):
        self.lost.append(reason)

    def on_hand_signs_back(self):
        self.back += 1


class Signs(CountsLosses, FakeBase):
    pass


class RemoteBase(FakeBase):
    def stop_skill(self, name, reason="", status=SkillStatus.STOPPED):
        self.stopped.append((name, reason))


class SlowToStop(CountsLosses, RemoteBase):
    """Its skills run on the robot: they are listed until the test says that it confirmed their end."""


def run(c, clock, seconds, seeing=None):
    """Tick at 10 Hz; with ``seeing``, an alive report every 0.5 s."""
    for n in range(round(seconds * 10)):
        c.watch_hand_signs()
        if seeing is not None and n % 5 == 0:
            send(c, "alive", seeing=seeing)
        clock[0] += 0.1


@pytest.fixture
def signs(clock):
    return Signs()


def test_a_working_skill_is_neither_lost_nor_restarted(signs, clock, caplog):
    run(signs, clock, 60, seeing=True)
    assert signs.lost == [] and signs.back == 0 and signs.stopped == [] and len(signs.started) == 1
    assert warnings(caplog) == []


@pytest.mark.parametrize("off", [-30.0, 30.0])
def test_a_sign_of_life_counts_whatever_its_age(signs, clock, off):
    # A clock corrected after the sync puts every age off. That may cost the commands, never the stop sign.
    clock_sync.set_offset(0.0)
    try:
        for _ in range(60):
            send(signs, "alive", sent_at=clock_sync.synced_time() + off, seeing=True)
            run(signs, clock, 0.5)
    finally:
        clock_sync.reset_offset()
    assert signs.lost == [] and signs.stopped == [] and len(signs.started) == 1


def test_a_silent_skill_is_lost_and_restarted_within_about_3_s(signs, clock, caplog):
    run(signs, clock, 30, seeing=True)
    run(signs, clock, 2.5)
    assert signs.lost == [] and signs.stopped == []
    run(signs, clock, 1)
    assert len(signs.lost) == 1 and signs.hand_signs_lost
    assert [name for name, _ in signs.stopped] == ["HandSignSkill"] and len(signs.started) == 2
    run(signs, clock, 10)
    assert len(signs.lost) == 1  # said once
    send(signs, "alive", seeing=True)
    assert signs.back == 1 and not signs.hand_signs_lost
    assert any("does not work" in w for w in warnings(caplog))


def test_a_skill_that_never_reports_backs_off(signs, clock):
    starts = []
    for _ in range(3000):
        n = len(signs.started)
        signs.watch_hand_signs()
        if len(signs.started) > n:
            starts.append(clock[0])
        clock[0] += 0.1
    waits = [b - a for a, b in zip(starts, starts[1:])]
    assert waits[0] == pytest.approx(15, abs=0.5) and max(waits) >= signs.hand_sign_retry_max_s - 0.5


def test_a_remote_skill_is_asked_to_stop_only_once(clock):
    # Each request would reset the core's own deadline, so it would never give up on a hung one.
    signs = SlowToStop()
    run(signs, clock, 30, seeing=True)
    run(signs, clock, 6)
    assert len(signs.stopped) == 1 and len(signs.started) == 1
    signs.running_skills.clear()  # the core gave up, or the robot confirmed
    run(signs, clock, 1)
    assert len(signs.started) == 2
    run(signs, clock, 16)
    assert len(signs.stopped) == 2  # the new run gets its own request


def test_a_blind_skill_is_lost_but_not_restarted(signs, clock):
    run(signs, clock, 20, seeing=True)
    run(signs, clock, 1, seeing=False)
    assert len(signs.lost) == 1
    run(signs, clock, 60, seeing=False)
    assert len(signs.lost) == 1 and signs.stopped == [] and len(signs.started) == 1
    run(signs, clock, 1, seeing=True)
    assert signs.back == 1


def test_the_first_report_has_15_s(signs, clock):
    run(signs, clock, 5, seeing=False)
    run(signs, clock, 9.5)
    assert signs.lost == [] and signs.stopped == []
    run(signs, clock, 1)
    assert len(signs.lost) == 1 and len(signs.stopped) == 1


def test_a_skill_that_keeps_ending_is_lost(signs, clock):
    run(signs, clock, 20, seeing=True)
    for _ in range(35):
        signs.running_skills.clear()
        run(signs, clock, 0.1)
    assert len(signs.lost) == 1


def test_a_deliberate_stop_gives_the_restart_its_time(signs, clock):
    run(signs, clock, 20, seeing=True)
    signs.stop_skill("HandSignSkill", reason="space")
    run(signs, clock, 10)
    assert signs.lost == [] and len(signs.started) == 2
    run(signs, clock, 6)
    assert len(signs.lost) == 1


def test_a_controller_that_stopped_watching_does_not_blame_the_skill(signs, clock):
    # As while the robot's link is down, or the control loop stalled.
    run(signs, clock, 20, seeing=True)
    clock[0] += 40
    run(signs, clock, 5)
    assert signs.lost == [] and signs.stopped == []
    run(signs, clock, 11)
    assert len(signs.lost) == 1 and len(signs.stopped) == 1


def test_a_report_from_another_module_proves_nothing(signs, clock):
    run(signs, clock, 16)
    send(signs, "alive", source="other", seeing=True)
    assert signs.hand_signs_lost and signs.back == 0


def test_a_skill_that_worked_has_no_more_start_time_left(signs, clock):
    run(signs, clock, 3, seeing=True)
    run(signs, clock, 3.5)
    assert len(signs.lost) == 1 and len(signs.stopped) == 1


def test_the_last_reports_of_a_stopped_skill_do_not_shorten_the_next_start(clock):
    c = SlowToStop()
    run(c, clock, 20, seeing=True)
    c.stop_skill("HandSignSkill", reason="space")
    run(c, clock, 0.5, seeing=True)  # until the robot confirms
    c.running_skills.clear()
    run(c, clock, 10)
    assert c.lost == [] and len(c.started) == 2 and len(c.stopped) == 1


def test_a_hung_skill_that_wakes_up_once_told_to_stop_proves_nothing(clock):
    c = SlowToStop()
    run(c, clock, 20, seeing=True)
    run(c, clock, 3.5)
    run(c, clock, 1, seeing=True)
    assert c.hand_signs_lost and c.back == 0


@pytest.mark.parametrize("asked", [False, True])
def test_no_sign_starts_anything_while_the_stop_sign_is_lost(clock, asked):
    c = SlowToStop()
    run(c, clock, 20, seeing=True)
    run(c, clock, 3.5 if asked else 1, seeing=None if asked else False)
    assert c.hand_signs_lost and bool(c.stopped) == asked
    started = len(c.started)
    send(c, "seen")
    send(c, "command")
    assert len(c.started) == started
    c.start_tool("walk")
    send(c, "stop", "Open_Palm")
    assert c.stopped[-1][0] == "WalkSkill"


def test_stopping_a_dead_skill_over_and_over_does_not_hide_the_loss(signs, clock):
    run(signs, clock, 20, seeing=True)
    for _ in range(3):
        signs.stop_skill("HandSignSkill", reason="space")
        run(signs, clock, 8)
    assert len(signs.lost) == 1


def test_a_camera_gone_dark_during_a_gap_is_lost_at_its_first_report(signs, clock):
    run(signs, clock, 20, seeing=True)
    clock[0] += 1.5
    run(signs, clock, 1, seeing=False)
    assert signs.lost == ["it sees no image"]


def test_a_command_on_its_way_when_the_skill_is_stopped_starts_nothing(clock):
    c = SlowToStop()
    run(c, clock, 20, seeing=True)
    c.stop_skill("HandSignSkill", reason="space")
    started = len(c.started)
    send(c, "command")
    run(c, clock, 0.3)
    send(c, "command")
    assert len(c.started) == started
    c.running_skills.clear()
    run(c, clock, 3)
    run(c, clock, 2, seeing=True)
    send(c, "command")
    assert c.started[-1][0] == "posture"


def test_a_sign_first_seen_while_lost_does_not_command_once_back(signs, clock):
    run(signs, clock, 20, seeing=True)
    run(signs, clock, 1, seeing=False)
    started = len(signs.started)
    send(signs, "seen")
    send(signs, "alive", seeing=True)
    send(signs, "command")
    assert len(signs.started) == started
    send(signs, "seen")
    send(signs, "command")
    assert signs.started[-1][0] == "posture"


def test_a_hook_that_fails_neither_ends_the_controller_nor_keeps_the_skill_from_its_restart(signs, clock, caplog):
    def fail(reason):
        raise RuntimeError("boom")

    run(signs, clock, 20, seeing=True)
    signs.on_hand_signs_lost = fail
    starts = signs.started.count(("hand_sign", {}))
    run(signs, clock, 10)
    assert signs.hand_signs_lost and "on_hand_signs_lost failed" in caplog.text
    assert signs.started.count(("hand_sign", {})) > starts
