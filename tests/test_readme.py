"""The README's samples work: the quick start's robot builds, and the braking one brakes while the palm is up."""

import re
import shutil
import socket
import sys
import time
import types
from pathlib import Path

import pytest
from solarian.core import Robot
from solarian.core.action import Action, ActionType, ModuleAction
from solarian.core.configs import ControllerConfig, RobotConfig
from solarian.core.event import Event
from solarian.core.module import Module
from solarian.core.observation import ModuleObs, Observation
from solarian.core.robot import RobotSchemaError

from solarian_hand_signs import HandSignSkill
from solarian_hand_signs import skill as hand_sign
from solarian_hand_signs.event import HandSignEvent
from solarian_hand_signs.recognizers.base import SignRecognizer

ROOT = Path(__file__).resolve().parents[1]
ZERO = {"vx": 0.0, "vy": 0.0, "wz": 0.0}


@pytest.fixture
def sample():
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(), re.S)
    (code,) = [b for b in blocks if "def on_hand_sign_stop" in b]
    namespace = {"__name__": "readme_sample"}
    exec(code, namespace)
    return namespace


@pytest.fixture
def controller(sample, tmp_path, monkeypatch):
    monkeypatch.setenv("SOLARIAN_CONF_PATH", str(tmp_path))
    names = ("action_sender_port", "action_receiver_port", "state_sender_port", "state_receiver_port")
    sockets = [socket.socket() for _ in names]
    for s in sockets:
        s.bind(("127.0.0.1", 0))
    ports = dict(zip(names, (s.getsockname()[1] for s in sockets)))
    for s in sockets:
        s.close()
    c = sample["MyController"](ControllerConfig(fps=10, connection={"ip": "127.0.0.1", **ports}))
    yield c
    # Also ends a stop skill that runs in its own process.
    c.stop_all_skills()
    c.context.destroy(linger=0)
    c.shm_manager.shutdown()


@pytest.fixture
def quick_start(tmp_path, monkeypatch):
    """Build the quick start's robot; ``quick_start(old, new)`` edits its schemas first."""
    for schema in (Action, ModuleAction, Observation, ModuleObs):
        monkeypatch.setattr(schema, "_active_subclass", None)
    monkeypatch.setattr(Robot, "_instance", None)
    monkeypatch.setenv("SOLARIAN_CONF_PATH", str(tmp_path / "conf"))
    modules = tmp_path / "conf" / "modules"
    modules.mkdir(parents=True)
    (modules / "arm.yaml").write_text("frequency: 10\n")
    (modules / "camera.yaml").write_text(
        "frequency: 10\nsensors:\n  camera: {port: \"0\", width: 64, height: 48, resize_width: 64, "
        "resize_height: 48, fps: 10, rotation: 0, channels: 3, color_mode: rgb}\n"
    )
    shutil.copy(ROOT / "solarian_hand_signs" / "templates" / "modules" / "signs.yaml", modules)

    class MyArmModule(Module):
        def control_step(self):
            pass

    arm = types.ModuleType("my_robot.modules.my_arm_module")
    arm.MyArmModule = MyArmModule
    for name in ("my_robot", "my_robot.modules"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, arm.__name__, arm)
    text = (ROOT / "README.md").read_text().split("## Quick start")[1].split("\n## ")[0]
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    built = []

    def build(old="", new=""):
        def run(name, marker):
            (code,) = [b for b in blocks if marker in b]
            module = types.ModuleType(name)
            monkeypatch.setitem(sys.modules, name, module)
            exec(code.replace(old, new) if old else code, module.__dict__)
            return module

        robot_class = run("my_robot.robot", "(Robot):").MyRobot
        run("my_robot.observation", "(Observation):")
        run("my_robot.action", "(Action):")
        # Before __init__, which may raise with its shared memory already open.
        built.append(robot_class.__new__(robot_class))
        built[-1].__init__(RobotConfig(img_compression_quality=80, fps=10, connection={
            "ip": "127.0.0.1", "action_sender_port": 1, "action_receiver_port": 2,
            "state_sender_port": 3, "state_receiver_port": 4,
        }))
        return built[-1]

    yield build
    for robot in built:
        robot.shm_manager.shutdown()


def test_the_quick_starts_robot_builds_and_its_camera_reaches_the_skill(quick_start, monkeypatch):
    frames = []

    class Recognizer(SignRecognizer):
        def recognize(self, frame, timestamp_ms):
            frames.append(frame)
            return []

    robot = quick_start()
    assert set(robot.action_queues) == set(robot.observation_buffers) == {"arm", "camera", "signs"}
    monkeypatch.setattr(hand_sign, "load_recognizer", lambda name: Recognizer)
    skill = HandSignSkill(params={"camera": "camera", "signs": "signs"},
                          observations=robot.observation_buffers, action_queues=robot.action_queues)
    skill.setup()
    robot.observation_buffers["camera"].put(Observation.zeros()["camera"])
    skill.control_step(0.1)
    skill.teardown()
    assert [frame.shape for frame in frames] == [(48, 64, 3)]


@pytest.mark.parametrize("entry", ["signs = SignsObs()", "signs = SignsAction()"])
def test_the_quick_start_needs_both_signs_entries(quick_start, entry):
    with pytest.raises(RobotSchemaError, match="signs"):
        quick_start(entry, "pass")


def test_the_sample_brakes_on_the_first_step_after_every_repeat_of_the_stop(controller):
    for _ in range(3):
        controller.handle_event(
            Event(HandSignEvent.HAND_SIGN, source="signs", data={"kind": "stop", "sign": "Open_Palm"},
                  timestamp=time.time())
        )
        action = controller._tick_skills()
        assert action is not None, "the stop skill commanded nothing before the next repeat"
        command = action.data["base"]
        assert int(command["action_type"]) == ActionType.SET_VELOCITY
        assert command["params"] == ZERO


def test_the_sample_stop_skill_ends_by_itself(controller, sample, monkeypatch):
    controller.start_tool("stop")
    name = sample["MyStopSkill"].registry_name()
    assert name in controller.running_skills
    later = time.monotonic() + 5
    monkeypatch.setattr(sample["time"], "monotonic", lambda: later)
    assert controller._tick_skills().data["base"]["params"] == ZERO
    assert name not in controller.running_skills


def test_both_documents_say_the_stop_skill_must_be_inline():
    readme = (ROOT / "README.md").read_text()
    braking = readme.split("## Changing what the controller does")[1].split("Methods of `SignCommands`")[0]
    assert "execution_mode = ExecutionMode.INLINE" in braking
    assert "must be `INLINE`" in braking
    notes = (ROOT / "solarian_hand_signs" / "agent" / "AGENTS.md").read_text()
    (mistakes,) = [line for line in notes.splitlines() if line.startswith("- Common mistakes")]
    assert "INLINE" in mistakes
