"""The whole path, from a hand in a frame to a running tool, on a robot that is none of ours."""

import socket
from types import SimpleNamespace

import numpy as np
import pytest
from solarian.core import Controller
from solarian.core.action import Action, ModuleAction
from solarian.core.configs import ControllerConfig
from solarian.core.execution import ExecutionMode
from solarian.core.skill import Skill, Tool
from solarian.utils.shared_memory.action_queue import ModuleActionQueue
from solarian.utils.shared_memory.observation_buffer import ObservationBuffer

from solarian_hand_signs import skill as hand_sign
from solarian_hand_signs.commands import SignCommands
from solarian_hand_signs.module import SignsModule
from solarian_hand_signs.recognizers.base import Hand, SignRecognizer
from solarian_hand_signs.skill import HandSignSkill


class FakeRecognizer(SignRecognizer):
    hands = []

    def recognize(self, frame, timestamp_ms):
        return list(self.hands)


class Wave(Skill):
    execution_mode = ExecutionMode.INLINE
    ends_by_itself = False
    torn_down = 0

    def control_step(self, dt):
        return None

    def teardown(self):
        Wave.torn_down += 1


class AnyController(SignCommands, Controller):
    tools = {
        "hand_sign": Tool(HandSignSkill, {"camera": "camera", "signs": "signs"}),
        "wave": Tool(Wave),
    }


def free_ports(count):
    sockets = [socket.socket() for _ in range(count)]
    try:
        for s in sockets:
            s.bind(("127.0.0.1", 0))
        return [s.getsockname()[1] for s in sockets]
    finally:
        for s in sockets:
            s.close()


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("SOLARIAN_CONF_PATH", str(tmp_path / "conf"))
    (tmp_path / "conf" / "skills").mkdir(parents=True)
    (tmp_path / "conf" / "skills" / "hand_sign.yaml").write_text(
        "commands:\n  Thumb_Up: {skill: wave, params: {times: 2}}\n"
    )


@pytest.fixture
def controller(project):
    ports = free_ports(4)
    names = ("action_sender_port", "action_receiver_port", "state_sender_port", "state_receiver_port")
    c = AnyController(ControllerConfig(fps=10, connection={"ip": "127.0.0.1", **dict(zip(names, ports))}))
    yield c
    # disconnect() returns early on a controller that never connected, and
    # pytest would then hang at exit.
    c.context.destroy(linger=0)
    c.shm_manager.shutdown()


@pytest.fixture
def signs(monkeypatch):
    # Declaring a project's Action makes it the process's: undone after the test.
    monkeypatch.setattr(Action, "_active_subclass", Action._active_subclass)

    class AnyAction(Action):
        signs = ModuleAction()

    module = SignsModule(SignsModule.config_class(**SignsModule.default_config), "signs")
    module.action_queue = ModuleActionQueue.local()
    module.observation_buffer = ObservationBuffer.local()
    module.runner.start()
    yield module
    module.runner.stop()


@pytest.fixture
def skill(project, signs, monkeypatch):
    monkeypatch.setattr(hand_sign, "load_recognizer", lambda name: FakeRecognizer)
    s = HandSignSkill(params={"camera": "camera", "signs": "signs"})
    frames = iter(range(10_000))
    s.observations = {"camera": SimpleNamespace(
        latest=lambda: {"image": SimpleNamespace(value=np.full((48, 64, 3), 100, np.uint8), timestamp=next(frames))},
    )}
    s.action_queues = {"signs": signs.action_queue}
    s.begin()
    yield s
    s.teardown()


def test_any_robot_obeys_and_stops(controller, signs, skill, monkeypatch):
    now = [100.0]

    def show(hands, frames):
        skill._recognizer.hands = hands
        for _ in range(frames):
            now[0] += 0.1
            with monkeypatch.context() as patch:
                patch.setattr(hand_sign.time, "monotonic", lambda: now[0])
                actions = skill.control_step(0.1)
            skill.dispatch(actions)
            signs.runner.tick()
            for event in signs.drain_events():
                controller.handle_event(event)

    wave = Wave.registry_name()
    show([], 12)  # a new skill wants to see the hands down first
    show([Hand("Thumb_Up", 0.9, 0.05)], 29)
    assert wave not in controller.running_skills
    show([Hand("Thumb_Up", 0.9, 0.05)], 3)
    assert wave in controller.running_skills
    assert controller._local_skills[wave].params == {"times": 2}
    torn_down = Wave.torn_down
    show([Hand("Open_Palm", 0.9, 0.05)], 3)
    assert Wave.torn_down == torn_down + 1
    assert wave not in controller.running_skills
