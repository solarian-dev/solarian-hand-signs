# solarian-hand-signs

Command a Solarian robot with your hands. The plugin recognizes single hand
signs on a camera and starts the tool of your controller that you map each one
to. An open palm stops the robot's skills.

It reads one static sign at a time: a thumb up, a fist, a finger pointing left.
It is **not** a sign language recognizer, and it does not read movements.

> **The stop sign is not an emergency stop.** By default it ends the robot's
> skills and does not brake. It works only while the camera, the hand-sign skill,
> the link and the controller all do, and a camera can miss a hand. Show the palm
> with the fingers pointing up: sideways or fingers down, it is usually not
> recognized. Keep a real emergency stop at hand, and see
> [Changing what the controller does](#changing-what-the-controller-does).

How far away a sign is read depends on the camera, its resolution and the light.
No distance is guaranteed, and sideways thumbs are the least proven: measure it on
your robot before you count on it. On a low camera,
[read only part of the image](#reading-only-part-of-the-image).

## Install

In your project's environment, from the project folder:

```bash
solarian install hand-signs                        # or: solarian install path/to/solarian-hand-signs
pip install --no-deps "mediapipe>=1.4,<2"
pip install "flatbuffers~=25.9"
```

`solarian install` adds the dependency to your project and copies
`conf/modules/signs.yaml` into it. The short name works if the package is on PyPI
or its folder is in your project or in your project's `plugins/`. Otherwise, give
the path.

MediaPipe is the model that reads the hands. It is a separate step because it
asks for `opencv-contrib-python`, which overwrites the `opencv-python` that
Solarian pins. `--no-deps` prevents that, and `flatbuffers` is the only other package
the hand recognizer needs. `pip check` will list `absl-py`, `sounddevice` and
`opencv-contrib-python` as missing: that is expected. MediaPipe is only needed
on the computer where the signs are recognized: the one that runs the robot
process, or the relay's if you [move the skill there](#where-the-signs-are-recognized).
The package's `mediapipe` extra holds what MediaPipe needs (`flatbuffers`), not
MediaPipe itself.
Without MediaPipe, the hand-sign skill fails at start with these two commands in
its message.

**Privacy.** Images are processed on that computer. According to its
[privacy notice](https://goo.gle/mediapipe-privacy), MediaPipe sends Google metrics
about its performance and use, not the images, and leaves it to you to get your
users' informed consent where the law requires it. You can use
[another recognizer](#adding-a-recognizer) instead.

`solarian install` calls `python -m pip`, and a venv made by uv has no pip.
Create it with:

```bash
uv venv --seed
```

## The signs

| Sign | Hand |
| --- | --- |
| `Open_Palm` | Open hand, fingers pointing up. The stop sign by default |
| `Closed_Fist` | Fist, thumb folded |
| `Thumb_Up`, `Thumb_Down`, `Thumb_Left`, `Thumb_Right` | Thumb out, the other fingers curled |
| `Pointing_Up`, `Pointing_Down`, `Pointing_Left`, `Pointing_Right` | Index finger out, the others curled |
| `Victory` | Index and middle fingers in a V |
| `ILoveYou` | Thumb, index and little fingers out |

`None` is a hand with no known sign. It is reserved: you cannot map it or use it
as the stop sign.

**Left and right are the image's.** If you face the camera and point to your own
right, the sign is `Pointing_Left`. The camera must give unmirrored frames, or
left and right swap.

How a sign counts, with the default settings:

- **The stop sign** counts at once (3 frames in a row), also with a second hand
  in view, and repeats every 0.5 s while it stays up. MediaPipe reads two hands
  at most: with more in view, it may miss the palm. Any raised open hand can count
  as one, also its back, and stop the skills by mistake.
- **Any other sign** counts only if you mapped it. Show one hand, close enough,
  and hold it for 3 s. Then lower your hand, without
  opening it (that can be a stop), for 1 s before the next sign, which
  counts from 3 s after the last command. The skill also wants to see no hand for
  1 s each time it starts, so a sign held through a restart does not command again.

## Quick start

This example moves an arm to a named pose with a thumb up. It uses `MoveSkill`
from the `solarian-move` plugin (`solarian install move`); any skill of yours works
the same way.

Keep your project's own class names, or update `my_robot/settings.py` to match.

**1. Declare the signs module on the robot**, next to your camera. It has no
hardware: it passes the signs on to the controller.

```python
from solarian.core import Robot
from solarian.core.opencv_module import OpenCVCameraModule
from solarian_hand_signs import SignsModule

from my_robot.modules.my_arm_module import MyArmModule


class MyRobot(Robot):
    arm = MyArmModule()
    camera = OpenCVCameraModule()
    signs = SignsModule()
```

The attribute name `signs` matches `conf/modules/signs.yaml`. The camera needs its
own `conf/modules/camera.yaml`, as any camera module does, with a `sim:` block to
run in simulation.

**2. Add both modules to the project's schemas.** Every module of a robot needs an
entry of its own name in the project's `Observation` and `Action`; without one the
robot does not start (`RobotSchemaError`). For `signs`, classes with no fields are
enough. In `my_robot/observation.py`:

```python
from solarian.core.observation import ModuleObs, Observation, SensorField

from my_robot.robot import MyRobot


class MyArmObs(ModuleObs):
    ...   # the fields you already have


class CameraObs(ModuleObs):
    image = SensorField(MyRobot.camera.camera.rgb_image)


class SignsObs(ModuleObs):
    pass


class MyObservation(Observation):
    arm = MyArmObs()
    camera = CameraObs()
    signs = SignsObs()
```

And in `my_robot/action.py`:

```python
from solarian.core.action import Action, ModuleAction


class MyArmAction(ModuleAction):
    ...   # the fields you already have


class CameraAction(ModuleAction):
    pass


class SignsAction(ModuleAction):
    pass


class MyAction(Action):
    arm = MyArmAction()
    camera = CameraAction()
    signs = SignsAction()
```

The skill reads the camera's field called `image`. If yours has another name, such
as `rgb_image`, write it in `conf/skills/hand_sign.yaml`: `image_field: rgb_image`.

**3. Add the `hand_sign` tool to the controller**, inherit `SignCommands` (before
`Controller`) and call `watch_hand_signs()` on every step:

```python
from solarian.core import Controller
from solarian.core.skill import Tool
from solarian_hand_signs import HandSignSkill, SignCommands
from solarian_move import MoveSkill


class MyController(SignCommands, Controller):
    tools = {
        "move": Tool(MoveSkill, {"arm": "arm"}),
        "hand_sign": Tool(HandSignSkill, {"camera": "camera", "signs": "signs"}),
    }

    def control_step(self):
        self.watch_hand_signs()
        return super().control_step()
```

`camera` and `signs` are the names of the two robot modules. Never add the key of
a module that moves (`arm`, `gripper`, `base`) to `hand_sign`: any skill that
moves it would then end the hand-sign skill, and the stop sign with it.

`watch_hand_signs()` starts the hand-sign skill and restarts it whenever it is
not running, waiting 2 s at first and up to 30 s if it keeps failing. The stop
sign works only while that skill runs.

**4. Map the signs** in `conf/skills/hand_sign.yaml`. You create this file:

```yaml
commands:
  Thumb_Up: {skill: move, params: {pose: home}}
```

`home` is a pose you have defined for `MoveSkill`.

`skill` is the **name of a tool** in your controller's `tools` (`move`), not a
skill class (`MoveSkill`). `params` is optional and goes over the params the
tool already has, but none may be called `name`, which is how the controller
passes the tool's own name. An entry takes no other key. Keep `params` short: the
skill refuses to start if a sign's report takes more than 512 bytes.

Try it in [simulation](https://solarian.dev/docs/simulation) first. It needs
`pip install "solarian[sim]"` and a `scene` on the robot class. The simulated camera cannot see your hands, so let the
skill read your webcam: set `hand_sign_webcam`, as in
[Choosing a camera](#choosing-a-camera). With no mapping at all, only the stop sign
works.

## Settings

Every key of `conf/skills/hand_sign.yaml`. Write only the ones you change. They
are read where the hand-sign skill runs, when it starts; only `execution_place` is
read by the controller. Keep the same `conf/` on every computer.

| Key | Default | Meaning |
| --- | --- | --- |
| `execution_place` | `${oc.select:deployment.hand_sign_execution_place,robot}` | `robot` or `server`, the relay. See [Where the signs are recognized](#where-the-signs-are-recognized) |
| `frequency` | `10.0` | Frames looked at per second. At least 1. Frames more than `grace_s` apart break a held sign, so with the default `grace_s` keep it at 5 or more; a slow camera or computer has the same effect |
| `image_field` | `image` | Name of the image in the camera's entry of your `Observation`. Not used with `webcam` |
| `crop` | `null` | The part of the image to look for hands in, `[left, top, size]` or `[left, top, width, height]`. See [Reading only part of the image](#reading-only-part-of-the-image) |
| `webcam` | `${oc.select:deployment.hand_sign_webcam,null}` | A camera the skill opens itself, instead of the camera module. See [Choosing a camera](#choosing-a-camera) |
| `recognizer` | `mediapipe` | Which recognizer reads the hands |
| `mediapipe.direction_band_deg` | `30` | Degrees a finger or thumb may lean from vertical or horizontal and still count as that direction. Above 0 and below 45 |
| `stop_sign` | `Open_Palm` | The sign that stops. Mandatory, it cannot be mapped, and it must be one the recognizer gives |
| `commands` | `{}` | Each sign's `skill` and `params` |
| `hold_s` | `3.0` | Seconds to hold a sign until it commands |
| `seen_s` | `1.0` | Seconds into the hold when the sign is reported as seen |
| `grace_s` | `0.3` | Seconds a held sign may drop out without starting over, plus up to the time between two frames |
| `release_s` | `1.0` | Seconds without any hand before another sign counts. An image too dark to show one starts them over |
| `cooldown_s` | `3.0` | Seconds after a command before another sign counts |
| `min_score` | `0.6` | Lowest recognizer score for a command sign, 0 to 1 |
| `min_area` | `0.01` | Smallest share of the whole image the hand must cover, also with a `crop`. Raise it to ignore people far away |
| `palm.frames` | `3` | Frames in a row with the stop sign before it stops. At least 1 |
| `palm.min_score` | `0.4` | Lowest recognizer score for the stop sign, 0 to 1. Under 0.5 it does not filter palms read from the fingers |
| `palm.repeat_s` | `0.5` | Seconds between stops while the stop sign stays up |

The `palm` block applies to whichever sign `stop_sign` names.

Your file is merged over the defaults key by key, except in `commands`, which has
rules of its own:

- **An entry replaces the default one whole.** No param of the old entry is left.
- **`null` removes an entry**: `Thumb_Up: null`.
- **An empty `commands:` removes them all**, as when you comment out every entry.
  The stop sign keeps working.

This plugin maps nothing by default, so the rules matter when you use a
robot's own version of the skill that brings a mapping.

## Choosing a camera

**A camera module (the usual way).** Put the name of any camera module of your
robot in the tool's `camera` param. In simulation it gives the rendered image. If
it gives no new frame for 2 s, the skill logs a warning, because the stop sign
does not work meanwhile, and keeps running.

**A webcam the skill opens itself.** Set `hand_sign_webcam` in a deployment:

```yaml
# conf/deployment/sim_webcam.yaml
extends: localhost
hand_sign_webcam: 0
```

```bash
solarian run-robot --sim -d sim_webcam             # the same -d for run-server and run-controller
```

This is the only way to use a real camera while the robot is simulated: in
simulation Solarian renders every camera you declare.

The value is a camera index (`solarian list-cameras` shows them) or anything
OpenCV opens, such as a video file or `rtsp://camera.local/stream`. The camera is
opened on the computer where the skill runs. After 2 s without a frame
(10 s for the first one) the skill fails, and `watch_hand_signs()` starts it
again. A video file therefore plays again from the start when it ends; one
shorter than `hand_sign_settled_s` (20 s) waits longer before each replay, up to
30 s.

## Where the signs are recognized

By default the hand-sign skill runs on the robot, next to the camera. If the
robot's computer is small, run it on the relay instead. In the deployment:

```yaml
# conf/deployment/lab.yaml
hand_sign_execution_place: server   # robot by default
```

Start all three processes with that deployment. The computer that runs
`solarian run-server` then needs this plugin, MediaPipe and the project with its
`conf/`. `host_skills` in `conf/server.yaml` must be true, its default.

- **The palm depends on one more link.** The images travel from the robot to the
  relay before anyone looks at them, so the stop sign is late or lost when that
  link is. `on_hand_signs_lost` tells you, seconds later.
- **The relay gets at most `preview_image_hz` images per second** (`conf/robot.yaml`,
  30 by default). Keep it at `frequency` or more.
- A `webcam` is then opened on the relay's computer.

The skill cannot run on the controller: `execution_place: controller` fails at start.

## Reading only part of the image

By default the skill looks for hands in the whole image. `crop` limits it to one
part, given as `[left, top, size]` or `[left, top, width, height]`, each a share of
the image from 0 to 1:

```yaml
# conf/skills/hand_sign.yaml
crop: [0.25, 0.0, 0.5]   # the top middle, half as wide and half as high as the image
```

MediaPipe shrinks what it is given to a small square, so the longer side of the
crop, in pixels, sets how small a far hand gets. Up to a square, making the shorter
side longer does not shrink it further. But a taller crop can also let in the other
hand, hanging, and a command needs a single hand in view.

Try it when a far palm is missed, or when the camera is low. In one test on a
robot dog standing, with one person and a 640 × 360 image, the whole image did
not give the palm at 1 m or 2 m: the hand was too small at 2 m, and at 1 m
something near the floor, probably the shoes, was read as two hands, which is all
MediaPipe reads. With the crop above, chosen on that same test, an upright palm
was read in every frame at both distances. MediaPipe alone missed one tilted
about 30 degrees at 1 m. The recognizer now also takes as a palm a hand with no
gesture whose four fingers are out and point up, and on those recordings the
tilted one now stops too. This was tried on a few recordings of one person, and
it can take another raised open hand for the stop sign.

> **A palm outside the crop does not stop the robot, and neither does one outside
> the camera's view.** In a later test with the same dog, standing level, a palm raised to face
> height or higher was not read at 1 m, with the crop or without it; at waist
> height it was. Test where the palm is seen, at each distance and in every
> posture of your robot, before you rely on it.

A crop does not make command signs easier to accept: they still have to cover
`min_area` of the whole image. In that test a thumb covered about 0.3% of it at
1 m and 0.1% at 2 m, under the default 1%. Lowering `min_area` can let in false
signs, so test it too.

`crop: null` in your project undoes one that a robot's plugin sets.

## The event

`SignsModule` emits `HandSignEvent.HAND_SIGN`. `SignCommands` already handles it;
handle it yourself only to add something, in a method not called
`obey_hand_sign`. Its `data`:

| `kind` | When | Other data |
| --- | --- | --- |
| `stop` | The stop sign is up | `sign` |
| `seen` | A mapped sign was held for `seen_s` | `sign`, `skill`, `params` |
| `command` | A mapped sign was held for `hold_s` | `sign`, `skill`, `params` |
| `alive` | Every 0.5 s while the skill runs | `seeing`, `False` once no image bright enough was recognized for 2 s |
| `progress` | Only with `webcam`, at most every 0.25 s | `status`, a short text such as `Thumb_Up 1.2/3s` |

Once the robot has synced its clock with the relay, every event also has `sent_at`:
when the robot sent it, on the relay's clock (`solarian.core.clock_sync.synced_time()`).

```python
from solarian.core.event import Event, event_handler
from solarian_hand_signs.event import HandSignEvent


class MyController(SignCommands, Controller):
    ...

    @event_handler(HandSignEvent.HAND_SIGN)
    def show_seen(self, event: Event):
        if event.data["kind"] == "seen":
            print(f"Keep holding {event.data['sign']}")
```

## Changing what the controller does

> **The default stop does not command a hold.** It ends every running skill
> except the hand-sign one, and sends nothing to the motors. A robot that can
> coast, or finish a motion it was already sent, keeps moving. Override
> `on_hand_sign_stop` to start a tool that brakes it.

This example is for a mobile base that takes `SET_VELOCITY`:

```python
import time

from solarian.core import Controller
from solarian.core.action import Action, ActionType
from solarian.core.execution import ExecutionMode
from solarian.core.skill import Skill, Tool
from solarian_hand_signs import HandSignSkill, SignCommands


class MyStopSkill(Skill):
    execution_mode = ExecutionMode.INLINE   # required, see below

    def setup(self):
        self._until = time.monotonic() + 1.0

    def control_step(self, dt):
        if time.monotonic() >= self._until:
            self.finish()
        return Action(
            action_type=ActionType.MODULE_ACTION,
            data={self.params["base"]: {
                "action_type": ActionType.SET_VELOCITY,
                "data": {},
                "params": {"vx": 0.0, "vy": 0.0, "wz": 0.0},
            }},
        )


class MyController(SignCommands, Controller):
    tools = {
        "hand_sign": Tool(HandSignSkill, {"camera": "camera", "signs": "signs"}),
        "stop": Tool(MyStopSkill, {"base": "base"}),
        # and your other tools
    }

    # and control_step, as in the quick start

    def on_hand_sign_stop(self, event):
        super().on_hand_sign_stop(event)   # end the other skills
        self.start_tool("stop")            # then brake
```

**The stop is not the next message the robot gets.** If a skill on the controller
had queued several actions in one step (a chunk), the controller sends what is left
of them first, one per control step. The stop and your brake go out after them.

**The stop skill must be `INLINE`**, and run on the controller (the default
place). The stop repeats every 0.5 s (`palm.repeat_s`) while the palm stays up,
and each repeat ends the stop skill and starts it again. By default a skill runs
in a process of its own, which can take longer than that to start: it would be
ended before its first step, and the robot would not brake until the palm goes
down. An inline skill takes its first step in the controller's own loop, with no
process to start.

Test it on your robot before you rely on it, and keep your emergency stop at
hand: a camera can miss a hand.

Methods of `SignCommands` you can override:

| Method | Default |
| --- | --- |
| `on_hand_sign_stop(event)` | Ends every skill except the hand-sign one |
| `hand_sign_busy(event)` | Returns `False`. Return `True` to refuse a `seen` or a `command`; it is never asked about a stop |
| `start_hand_sign(sign, skill, params)` | Calls `self.start_tool(skill, **params)`. Raise an exception to refuse; it is logged |
| `on_hand_sign_progress(status)` | Does nothing. Show the `progress` text here |
| `on_hand_signs_lost(reason)` | Does nothing. The stop sign stopped working: warn people, and stop what a sign started |
| `on_hand_signs_back()` | Does nothing. The stop sign works again |

A sign first seen while busy does not fire when the robot becomes free: show it
again.

Class attributes you can change:

| Attribute | Default | Meaning |
| --- | --- | --- |
| `hand_sign_tool` | `"hand_sign"` | Name of the tool that runs the hand-sign skill |
| `hand_sign_max_age_s` | `0.8` | A `seen` or `command` older than this counts as busy. A stop is always obeyed |
| `hand_sign_retry_s` | `2.0` | First wait between restarts; it doubles each time |
| `hand_sign_retry_max_s` | `30.0` | Longest wait between restarts |
| `hand_sign_settled_s` | `20.0` | Seconds running after which the wait starts over |
| `hand_sign_silent_s` | `3.0` | Seconds without a sign of life after which the hand signs are lost |
| `hand_sign_first_s` | `15.0` | The same for a skill that just started, which loads a model and opens a camera |

The age is measured on the relay's clock. Solarian syncs the robot and the
controller to it when they connect, so their own clocks may differ, except when:

- Either could not sync, for example because the relay was not up yet. Its log
  says `Clock sync failed`, and the age compares their own clocks: a robot a
  tenth of a second ahead is then enough to ignore every sign but the stop.
- A clock is corrected later, as NTP may do shortly after boot. Restart the robot
  and the controller to sync them again.

The log gives the age of each sign it ignores. A negative one, or one of many
seconds, means that the clocks differ.

### When the stop sign stops working

The skill sends an `alive` report every 0.5 s by the same path as the stop sign,
so one that arrives shows that a stop would too. `SignCommands` watches them:

- **No report for 3 s** (the skill hung, or its end was lost on the way): it logs
  a warning, calls `on_hand_signs_lost`, and stops and restarts the skill.
- **Reports, but no image for 2 s,** or only ones too dark to show a hand (a
  covered lens, a dark room): it warns and calls `on_hand_signs_lost`. It does
  not restart the skill, which would not repair a camera module. A lens covered
  by something that lets light through is not noticed.

`self.hand_signs_lost` says which state you are in. Meanwhile no sign starts
anything, and a stop sign that does arrive is still obeyed. This takes seconds to notice:
it does not replace an emergency stop. The skill runs in a thread, so one stuck
inside a library cannot be ended: a new one starts beside it, and if that hangs
too, restart the process it runs in, the robot's or the relay's.

Call `watch_hand_signs()` on every step. After a gap of over 1 s, such as a lost
link, the skill gets 15 s again before it counts as lost. Install the same
version of this plugin on the robot, the controller and, if it runs the skill, the relay.

## A version for one robot

A robot's plugin or project can subclass `HandSignSkill` to bring its own mapping
and limit what signs may do:

```python
from solarian_hand_signs import HandSignSkill


class MyHandSignSkill(HandSignSkill):
    @classmethod
    def check_commands(cls, commands):
        for sign, command in commands.items():
            if command["skill"] != "move":
                raise ValueError(f"{sign}: signs may only start 'move'")
```

- `check_commands` gets the final mapping when the skill starts. A `ValueError`
  makes the skill fail with your message, and then the stop sign does not work
  either.
- `tracker_class` is the class that decides when a sign counts. Set it to a
  subclass of `solarian_hand_signs.tracker.SignTracker` to change that.
- A `hand_sign.yaml` next to the subclass's Python file holds its own defaults.
  Write only what differs: the order is this plugin's defaults, then that file,
  then the project's `conf/skills/hand_sign.yaml`. In a plugin, list it in
  `[tool.setuptools.package-data]`.

Use the subclass in the `hand_sign` tool instead of `HandSignSkill`.

## Adding a recognizer

Another model can replace MediaPipe. Subclass `SignRecognizer`:

```python
from solarian_hand_signs.recognizers.base import NO_GESTURE, Hand, SignRecognizer


class MyRecognizer(SignRecognizer):
    signs = frozenset({"Open_Palm", "Thumb_Up"})   # all it can give, without NO_GESTURE

    def __init__(self, cfg):
        super().__init__(cfg)
        self.model = load_my_model(cfg["model_path"])   # yours

    def recognize(self, frame, timestamp_ms):
        return [Hand(sign=h.name or NO_GESTURE, score=h.score, area=h.area) for h in self.model(frame)]

    def close(self):
        self.model.close()
```

- `signs` is optional. With it, the skill refuses to start if `stop_sign` or a
  mapped sign is not in the set. Without it, a mistyped `stop_sign` goes unnoticed
  and nothing stops the robot.
- `frame` is an RGB image and `timestamp_ms` always increases.
- `score` goes from 0 to 1, and `area` is the share of the frame it was given
  that the hand covers. With a `crop`, the skill turns it into a share of the
  whole image.
- Return **every** visible hand, two at least, with `NO_GESTURE` for a hand whose
  sign you do not know. A command needs exactly one hand in view, and the next
  one waits until no hand is.

Register it in your package's `pyproject.toml` and reinstall the package:

```toml
[project.entry-points."solarian.hand_sign_recognizers"]
my_model = "my_package.recognizer:MyRecognizer"
```

Then choose it in `conf/skills/hand_sign.yaml`. The block with its name is the
`cfg` it receives:

```yaml
recognizer: my_model
my_model: {model_path: models/hands.bin}
```

## The number 180

`HandSignAction.REPORT` and `HandSignEvent.HAND_SIGN` are both number 180.
Solarian does not warn about a repeated number, so do not use 180 for an action or
event type of your own.

## Development

See the [architecture guide](https://github.com/solarian-dev/solarian-hand-signs/blob/main/docs/ARCHITECTURE.md) for the frame-to-tool
path, stop priority, restart behavior and where to test each contract.

```bash
pip install -e ".[dev]"
pytest
```

`AGENTS.md` and `.agents/skills/` guide coding agents that work on this plugin.
`solarian agent sync` regenerates them; put your own notes in `.agents/NOTES.md`.
`solarian_hand_signs/agent/AGENTS.md` is what the plugin teaches agents in the
projects that install it.

## License

[Apache License 2.0](https://github.com/solarian-dev/solarian-hand-signs/blob/main/LICENSE). Copyright 2026 PrimaryKey Inc. See [NOTICE](https://github.com/solarian-dev/solarian-hand-signs/blob/main/NOTICE).

The bundled gesture model is Google's MediaPipe gesture recognizer, also under
[Apache-2.0](https://github.com/solarian-dev/solarian-hand-signs/blob/main/solarian_hand_signs/assets/LICENSE-mediapipe-gesture-model).

Solarian and the Solarian logo are trademarks of PrimaryKey Inc. See the [trademark policy](https://github.com/solarian-dev/solarian/blob/main/TRADEMARKS.md).
