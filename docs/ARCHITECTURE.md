# How a hand sign reaches a controller

This is the implementation guide for `solarian-hand-signs`. See the
[quick start](../README.md#quick-start) for project wiring and the
[event reference](../README.md#the-event) for payload fields.

## Ownership and data flow

The recognizer knows what a hand looks like. The tracker decides when a
sign counts. The controller owns the robot's tools and decides whether a
request may run. This separation lets a recording exercise the same timing
logic as a live camera without loading a robot driver.

```text
Robot process
  Camera observation or local video reader
    -> HandSignSkill (thread)
       -> SignRecognizer.recognize(RGB, timestamp_ms) -> list[Hand]
       -> SignTracker.update(hands, now) -> reports
    -> HandSignAction.REPORT addressed to the configured signs module
    -> SignsModule (inline) -> HandSignEvent.HAND_SIGN
Relay
    -> Controller process
       -> SignCommands.obey_hand_sign(event)
          -> stop hook | health and progress | admission checks -> start_tool
```

With `execution_place: server` the relay hosts HandSignSkill instead. It reads
the observations the robot publishes, and its reports go to the same SignsModule
on the robot, so everything after the report is unchanged.

A skill returns actions. [SignsModule](../solarian_hand_signs/module.py)
converts their parameters into events without operating hardware. The
[action](../solarian_hand_signs/action.py) and [event](../solarian_hand_signs/event.py)
each use 180 in their respective namespaces. Treat these numbers and the
payload as a contract across processes. Both ends need compatible versions.

A recognized sign is evidence of intent. Only the controller has the tool
registry, current tasks and preemption policy. Mapping directly to an actuator
would bypass those checks. In particular, **the default stop cancels other
skills but sends no motor command**. A robot that can coast needs its own
braking behavior and independent supervision of motion authority.

## From a frame to a report

1. [HandSignSkill](../solarian_hand_signs/skill.py) reads the most recent image
   from the named observation field. For this source it skips samples whose
   timestamps differ from the last accepted stamp by less than 5 ms. An
   explicitly configured video source instead supplies BGR frames through
   the skill's own reader, converted to RGB before recognition.
   With `crop` set, only that part of it goes on to the recognizer and to the
   brightness check, and each hand's area is scaled back to the whole image.
2. The [recognizer contract](../solarian_hand_signs/recognizers/base.py) takes
   strictly increasing timestamps in milliseconds. These order inference
   calls. Camera capture time and queue delay must be measured separately.
   A backend should report every visible hand, including unclassified hands
   with the reserved label `"None"`. An empty list means no hand was seen.
3. [SignTracker](../solarian_hand_signs/tracker.py) uses monotonic seconds
   supplied by its caller. Each update represents an actual classification.
   A duplicate poll or a failed inference should never be replayed as an empty
   scene. A gap longer than `grace_s` resets the pending command and the
   no-hand interval on the next update. A frame too dark to show a hand goes
   to `blind_frame` instead, and restarts the no-hand interval.
4. The skill queues reports for the module named by its `signs` parameter.
   Progress is optional and health is appended after stop and command
   reports. The relay transports the resulting events to the controller.

### Two paths through the tracker

| Condition | What happens |
| --- | --- |
| Stop sign on any hand | Its score and consecutive-frame count apply independently of command filters. On confirmation the pending command is cleared and release becomes mandatory. A held stop repeats at a limited rate. |
| One eligible mapped hand | The tracker may emit `seen`, then emits `command` only on a frame showing the held sign. A brief dropout can be tolerated. |
| Two hands, including an unclassified hand | The frame cannot issue a normal command. A qualifying stop still takes precedence. |
| Startup, restart or an issued command | The live skill requires a continuous interval of frames without hands before accepting the next command. Cooldown after a command runs concurrently. |

The skill calls `require_release()` in setup. Constructing a bare tracker
for replay does not do this. Record whether a replay starts at skill startup
or in the middle of a stream. When specializing the tracker, set
`tracker_class` so setup applies the same release rule to the actual instance.

## Admission and supervision

[SignCommands](../solarian_hand_signs/commands.py) handles a stop before
checking source, age, busy state or visibility. The default handler attempts
to stop each other running skill even if one cancellation raises. A project
can override `on_hand_sign_stop`. Test the effect of repeated stops on the
actual execution mode of the braking skill.

For `seen`, `command` and `alive` the source must match the configured signs
module. A `seen` event rejected as busy blocks the matching command even if
the controller becomes free during the hold. A command also gets its own
age and busy checks. By default, event age must lie between −50 ms and
800 ms. It is measured on the relay's clock: the signs module adds `sent_at`
if the robot is synced to it, and the controller uses it if synced too.
Otherwise the check compares the wall clocks of both hosts, which must then
be aligned. The local hold and restart timers use monotonic time.

Call `watch_hand_signs()` on each control tick while the channel can deliver
reports. A skill can still appear in the running list while its reader is
stuck. Health therefore travels along the same route as a stop.

| Observation | Default behavior |
| --- | --- |
| Inference succeeds and reports a hand, or sampled luminance (of the crop, if one is set) has a 99th percentile above 12 | Refresh the time of the last useful classification. This brightness heuristic cannot prove that a particular gesture will be recognizable. |
| Reports continue but the last useful classification is at least 2 s old | The skill reports `seeing=False`. Once health is established or startup grace expires, the controller marks signs lost and blocks normal sign commands. A running, reporting skill can recover in place. |
| No `alive` reports for 3 s and the run's startup allowance has expired | Request a stop of the unresponsive skill. Wait for it to leave the running set before starting another. Retry delays double from 2 s up to 30 s and reset after 20 s of uptime. |
| A valid seeing report returns | Clear the lost state and notify the project through `on_hand_signs_back`. Motion recovery remains a project decision. |

The skill targets an `alive` report every 0.5 s once it sees a useful frame
or reaches the blindness threshold. The controller allows 15 s at startup.
A gap of more than 1 s between supervisor calls renews the grace period.
These timers depend on the controller making progress. They do not bound
physical stopping time.

A missing camera-module frame leaves the skill waiting for its producer.
A local reader that supplies no first frame within 10 s, or no subsequent
frame for 2 s, fails the skill so a restart can reopen it. An open call
that blocks before polling is a different failure. Twenty consecutive
recognizer exceptions also fail the skill.

## Configuration and extension points

- [Base settings](../solarian_hand_signs/hand_sign.yaml) are inherited by a
  robot subclass and then overridden by project configuration. Each sign
  mapping replaces its entire inherited entry. A null entry removes that
  sign. A null `commands:` clears all mappings. An omitted key inherits.
- `skill` names a controller **tool**. Its parameters must survive a MessagePack
  round trip and fit the action queue. Setup checks the serialized command
  against the queue's byte limit. Keep large objects out of reports.
- The generic mapping starts empty. The stop sign is mandatory and cannot
  be mapped as a command. A recognizer that declares its vocabulary lets
  setup reject unsupported signs before the first frame.
- Add a backend through `solarian.hand_sign_recognizers`. Keep native
  dependencies local to that backend. The [MediaPipe implementation](../solarian_hand_signs/recognizers/mediapipe.py)
  is optional. Registration and package data live in [pyproject.toml](../pyproject.toml).
- Keep robot limits and allowed mappings in the consuming plugin. Put
  posture, authority, feedback and interruption decisions in the project.
  See [specializing the skill](../README.md#a-version-for-one-robot).

## Where to test a change

| Change | Evidence |
| --- | --- |
| Recognition or geometry | [Backend tests](../tests/test_mediapipe.py) and [discovery tests](../tests/test_recognizers.py) |
| Hold, release or stop priority | [Tracker sequences](../tests/test_tracker.py) with a supplied clock |
| Missing frames, reports or startup | [Skill lifecycle](../tests/test_skill.py) and [module delivery](../tests/test_module.py) |
| Tool selection, rejection or recovery | [Controller tests](../tests/test_commands.py) |
| Distribution and project wiring | [Packaging](../tests/test_packaging.py), [independent consumer](../tests/test_any_robot.py) and [README examples](../tests/test_readme.py) |

Run the plugin suite from its root with `python -m pytest -q tests`.
A plugin test can prove that a stop request arrived. Measuring braking,
latency under load and motion after reconnection belongs in each consumer.
