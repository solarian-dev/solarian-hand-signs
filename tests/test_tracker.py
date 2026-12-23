"""SignTracker: when a hand sign is a stop, is shown as seen, or becomes a command."""

import pytest

from solarian_hand_signs.recognizers.base import NO_GESTURE, Hand
from solarian_hand_signs.tracker import SignTracker, check_commands

CFG = {
    "stop_sign": "Open_Palm",
    # Victory stays unmapped: a test below holds it up as an unmapped sign.
    "commands": {
        "Closed_Fist": {"skill": "posture", "params": {"posture": "lock"}},
        "Thumb_Down": {"skill": "posture", "params": {"posture": "lie_down"}},
        "Thumb_Up": {"skill": "posture", "params": {"posture": "stand_up"}},
        "Pointing_Up": {"skill": "walk", "params": {"forward_m": 0.3}},
        "Pointing_Down": {"skill": "walk", "params": {"forward_m": -0.3}},
        "Pointing_Left": {"skill": "walk", "params": {"lateral_m": 0.3}},
        "Pointing_Right": {"skill": "walk", "params": {"lateral_m": -0.3}},
        "Thumb_Left": {"skill": "walk", "params": {"turn_deg": 45}},
        "Thumb_Right": {"skill": "walk", "params": {"turn_deg": -45}},
    },
    "hold_s": 3.0,
    "seen_s": 1.0,
    "grace_s": 0.3,
    "release_s": 1.0,
    "cooldown_s": 3.0,
    "min_score": 0.6,
    "min_area": 0.01,
    "palm": {"frames": 3, "min_score": 0.4, "repeat_s": 0.5},
}
FIST = Hand("Closed_Fist", 0.9, 0.05)
PALM = Hand("Open_Palm", 0.9, 0.05)
LOCK = {"skill": "posture", "params": {"posture": "lock"}}


def run(tracker, frames, fps=10.0, start=0.0):
    """Feed ``frames`` (each a list of hands) at ``fps``; every report with the time it came."""
    out = []
    for i, hands in enumerate(frames):
        now = start + i / fps
        out += [(round(now, 2), r) for r in tracker.update(hands, now)]
    return out


def test_a_sign_held_3_s_is_seen_at_1_s_and_a_command_at_3_s_once():
    reports = run(SignTracker(CFG), [[FIST]] * 40)
    assert reports == [
        (1.0, {"kind": "seen", "sign": "Closed_Fist", **LOCK}),
        (3.0, {"kind": "command", "sign": "Closed_Fist", **LOCK}),
    ]


def test_a_sign_that_stops_or_changes_before_3_s_is_cancelled():
    frames = [[FIST]] * 20 + [[]] * 5 + [[FIST]] * 20
    assert [r["kind"] for _, r in run(SignTracker(CFG), frames)] == ["seen", "seen"]
    thumb = Hand("Thumb_Up", 0.9, 0.05)
    frames = [[FIST]] * 20 + [[thumb]] * 20
    assert [r["kind"] for _, r in run(SignTracker(CFG), frames)] == ["seen", "seen"]


def test_one_dropped_or_misread_frame_does_not_start_over():
    frames = [[FIST]] * 15 + [[]] + [[FIST]] * 20
    assert [r["kind"] for _, r in run(SignTracker(CFG), frames)] == ["seen", "command"]
    frames = [[FIST]] * 15 + [[Hand("Thumb_Up", 0.9, 0.05)]] + [[FIST]] * 20
    assert run(SignTracker(CFG), frames)[-1] == (3.0, {"kind": "command", "sign": "Closed_Fist", **LOCK})


def test_a_command_goes_out_only_on_a_frame_that_shows_the_sign():
    # Lowered at 2.9 s: 3.0 s falls in the grace, with no fist in sight.
    frames = [[FIST]] * 30 + [[]] * 10
    assert [r["kind"] for _, r in run(SignTracker(CFG), frames)] == ["seen"]


@pytest.mark.parametrize("hands", [
    [Hand("Closed_Fist", 0.3, 0.05)],                       # unsure
    [Hand("Closed_Fist", 0.9, 0.001)],                      # too far
    [FIST, Hand("Thumb_Up", 0.9, 0.05)],                    # two hands
    [Hand("Victory", 0.9, 0.05)],                           # not mapped
])
def test_a_command_needs_one_near_sure_mapped_hand(hands):
    assert run(SignTracker(CFG), [hands] * 40) == []


def test_a_weak_hand_gives_no_report_and_a_held_thumb_down_one_command():
    for sign in ("Thumb_Left", "Pointing_Right"):
        assert run(SignTracker(CFG), [[Hand(sign, 0.4, 0.05)]] * 40) == []
    reports = run(SignTracker(CFG), [[Hand("Thumb_Down", 0.75, 0.06)]] * 51)
    assert [r["params"] for _, r in reports if r["kind"] == "command"] == [{"posture": "lie_down"}]


def test_a_fist_held_on_is_one_command_and_the_next_waits_for_the_hand_to_come_down_and_the_cooldown():
    assert [r["kind"] for _, r in run(SignTracker(CFG), [[FIST]] * 100)] == ["seen", "command"]
    # Down at once and up again: nothing counts until the cooldown is over.
    reports = run(SignTracker(CFG), [[FIST]] * 31 + [[]] * 15 + [[FIST]] * 70)
    commands = [t for t, r in reports if r["kind"] == "command"]
    assert len(commands) == 2 and commands[1] - commands[0] >= CFG["cooldown_s"] + CFG["hold_s"] - 0.01


def test_the_hand_counts_as_down_only_with_no_command_sign_for_release_s():
    unsure_fist = Hand("Closed_Fist", 0.3, 0.05)
    # Held on after the command, read unsure now and then: still up, one command only.
    frames = [[FIST]] * 31 + [[unsure_fist], [FIST]] * 40
    assert [r["kind"] for _, r in run(SignTracker(CFG), frames)] == ["seen", "command"]


def test_an_open_palm_stops_after_3_frames_and_again_while_it_stays_up():
    reports = run(SignTracker(CFG), [[PALM]] * 12)
    assert [t for t, r in reports] == [0.2, 0.7]
    assert all(r == {"kind": "stop", "sign": "Open_Palm"} for _, r in reports)


def test_the_palm_has_lax_filters_and_cuts_a_sign_being_held():
    far_unsure_palm = Hand("Open_Palm", 0.45, 0.001)
    frames = [[FIST]] * 25 + [[far_unsure_palm, FIST]] * 3 + [[FIST]] * 5
    reports = run(SignTracker(CFG), frames)
    assert [r["kind"] for _, r in reports] == ["seen", "stop"]


def test_another_sign_can_be_the_stop():
    cfg = {**CFG, "stop_sign": "Victory"}
    reports = run(SignTracker(cfg), [[Hand("Victory", 0.9, 0.05)]] * 3)
    assert reports == [(0.2, {"kind": "stop", "sign": "Victory"})]
    assert run(SignTracker(cfg), [[PALM]] * 40) == []


def test_a_hand_only_for_stopping_stops_and_never_commands():
    loose = Hand("Open_Palm", 0.9, 0.05, stop_only=True)
    assert [r["kind"] for _, r in run(SignTracker(CFG), [[loose]] * 4)] == ["stop"]
    mapped = {**CFG, "stop_sign": "Closed_Fist", "commands": {"Open_Palm": LOCK}}
    tracker = SignTracker(mapped)
    assert run(tracker, [[loose]] * 40) == [] and tracker.progress([loose], 4.0) == "Unclear sign"
    assert [r["kind"] for _, r in run(SignTracker(mapped), [[PALM]] * 40)] == ["seen", "command"]


def test_empty_commands_still_stop():
    tracker = SignTracker({**CFG, "commands": {}})
    assert run(tracker, [[FIST]] * 40) == []
    assert run(tracker, [[PALM]] * 3, start=4.0) == [(4.2, {"kind": "stop", "sign": "Open_Palm"})]


def test_stop_held_stays_true_between_stop_reports():
    tracker = SignTracker(CFG)
    assert tracker.stop_held is False
    held, stops = [], []
    for i in range(12):
        stops.append(bool(tracker.update([PALM], i / 10)))
        held.append(tracker.stop_held)
    assert held == [False] * 2 + [True] * 10
    assert stops.count(True) == 2
    tracker.update([], 1.2)
    assert tracker.stop_held is False


def test_palm_still_stops_while_waiting_for_release_and_needs_a_fresh_hand():
    frames = [[FIST]] * 31 + [[PALM]] * 22 + [[FIST]] * 40
    kinds = [r["kind"] for _, r in run(SignTracker(CFG), frames)]
    assert "stop" in kinds and kinds.count("command") == 1


def test_unclear_visible_hand_cannot_rearm_a_second_turn():
    cfg = {**CFG, "hold_s": 1.0, "seen_s": 0.4, "cooldown_s": 1.0}
    right = Hand("Thumb_Right", 0.99, 0.20)
    unclear = Hand(NO_GESTURE, 0.99, 0.20)
    held = [[right]] * 16
    frames = held + [[unclear]] * 20 + held + [[unclear]] * 20 + held
    frames += [[]] * 7 + [[unclear]] + [[]] * 7 + held
    frames += [[]] * 14 + held
    sent = [t for t, r in run(SignTracker(cfg), frames) if r["kind"] == "command"]
    assert len(sent) == 2 and sent[1] > 12.0


def test_a_camera_outage_does_not_count_towards_a_held_command_or_release():
    tracker = SignTracker(CFG)
    run(tracker, [[FIST]] * 29)
    assert tracker.update([FIST], 8.0) == []
    reports = [r for i in range(1, 33) for r in tracker.update([FIST], 8 + i / 10)]
    assert [r["kind"] for r in reports] == ["seen", "command"]
    tracker.update([], 20.0)
    assert not any(tracker.update([FIST], 20 + i / 10) for i in range(1, 40))


def test_a_blind_frame_is_forgiven_no_longer_than_one_that_misses_the_sign():
    tracker = SignTracker(CFG)
    run(tracker, [[FIST]] * 20)  # last seen at 1.9 s
    tracker.update([], 2.1)
    tracker.blind_frame(2.3)
    assert run(tracker, [[FIST]] * 10, start=2.35) == []


def test_progress_explains_release_and_cooldown():
    tracker = SignTracker(CFG)
    run(tracker, [[FIST]] * 31 + [[]] * 5)
    assert tracker.progress([], 3.5) == "Lower hand"
    run(tracker, [[]] * 10, start=3.6)
    assert tracker.progress([], 4.5) == "Wait 1.5s"


def test_progress_names_the_stop_sign_not_a_palm():
    tracker = SignTracker(CFG)
    run(tracker, [[PALM]] * 3)
    assert tracker.progress([PALM], 0.2) == "Stop sign - STOP"


def test_a_moving_command_carries_its_params():
    reports = run(SignTracker(CFG), [[Hand("Pointing_Left", 0.9, 0.05)]] * 31)
    walk = {"sign": "Pointing_Left", "skill": "walk", "params": {"lateral_m": 0.3}}
    assert reports == [(1.0, {"kind": "seen", **walk}), (3.0, {"kind": "command", **walk})]


@pytest.mark.parametrize(("commands", "sign"), [
    ({"Thumb_Up": "stand_up"}, "Thumb_Up"),
    ({"Thumb_Up": None}, "Thumb_Up"),
    ({"Thumb_Up": {}}, "Thumb_Up"),
    ({"Thumb_Up": {"skill": ""}}, "Thumb_Up"),
    ({"Thumb_Up": {"skill": "walk", "params": [1]}}, "Thumb_Up"),
    ({"Thumb_Up": {"skill": "walk", "parms": {"forward_m": 0.3}}}, "Thumb_Up.*parms"),
    ({"Open_Palm": {"skill": "walk"}}, "Open_Palm"),
    ({"None": {"skill": "walk"}}, "'None'"),
    ({None: {"skill": "walk"}}, "None"),
])
def test_a_malformed_mapping_names_its_sign(commands, sign):
    with pytest.raises(ValueError, match=sign):
        check_commands(commands, "Open_Palm")
    with pytest.raises(ValueError, match=sign):
        SignTracker({**CFG, "commands": commands})


@pytest.mark.parametrize("commands", [None, [], "walk"])
def test_commands_must_be_a_mapping(commands):
    with pytest.raises(ValueError, match="commands"):
        SignTracker({**CFG, "commands": commands})


@pytest.mark.parametrize("stop_sign", [None, "", "None"])
def test_the_stop_sign_is_mandatory_and_never_no_gesture(stop_sign):
    with pytest.raises(ValueError, match="stop_sign"):
        SignTracker({**CFG, "stop_sign": stop_sign})
    with pytest.raises(ValueError, match="stop_sign"):
        SignTracker({key: value for key, value in CFG.items() if key != "stop_sign"})


def test_a_param_cannot_be_called_name():
    # start_tool(name, **params) would get two names.
    with pytest.raises(ValueError, match="Thumb_Up.*'name'.*start_tool"):
        check_commands({"Thumb_Up": {"skill": "greet", "params": {"name": "Ann"}}}, "Open_Palm")


@pytest.mark.parametrize("frames", [0, -1, 0.5, float("nan"), float("inf"), None])
def test_palm_frames_below_one_is_refused(frames):
    # 0 would stop on every frame, with no hand in sight.
    with pytest.raises(ValueError, match=rf"palm\.frames.*{frames}"):
        SignTracker({**CFG, "palm": {**CFG["palm"], "frames": frames}})


@pytest.mark.parametrize("score", [-0.1, 1.1, 40, float("nan"), float("inf"), None])
def test_a_score_is_between_0_and_1(score):
    with pytest.raises(ValueError, match=rf"palm\.min_score.*{score}"):
        SignTracker({**CFG, "palm": {**CFG["palm"], "min_score": score}})
    with pytest.raises(ValueError, match=rf"hand_sign: min_score.*{score}"):
        SignTracker({**CFG, "min_score": score})


def test_the_ends_of_the_ranges_are_accepted():
    for score in (0, 1):
        SignTracker({**CFG, "min_score": score, "palm": {"frames": 1, "min_score": score, "repeat_s": 0.5}})


def test_require_release_holds_commands_until_the_hands_come_down():
    tracker = SignTracker(CFG)
    tracker.require_release()
    assert run(tracker, [[FIST]] * 50) == []
    # Nine tenths of release_s is not enough, and starts over.
    assert run(tracker, [[]] * 10 + [[FIST]] * 40, start=5.0) == []
    reports = run(tracker, [[]] * 11 + [[FIST]] * 31, start=10.0)
    assert [(t, r["kind"]) for t, r in reports] == [(12.1, "seen"), (14.1, "command")]


def test_require_release_leaves_the_stop_sign_alone():
    tracker = SignTracker(CFG)
    tracker.require_release()
    assert run(tracker, [[PALM]] * 3) == [(0.2, {"kind": "stop", "sign": "Open_Palm"})]


def test_require_release_drops_a_sign_already_being_held():
    tracker = SignTracker(CFG)
    run(tracker, [[]] * 5 + [[FIST]] * 25)
    tracker.require_release()
    assert run(tracker, [[FIST]] * 20, start=3.0) == []
    reports = run(tracker, [[]] * 11 + [[FIST]] * 11, start=5.0)
    assert [(t, r["kind"]) for t, r in reports] == [(7.1, "seen")]


def test_params_default_to_empty_and_are_copied():
    assert check_commands({"Victory": {"skill": "wave"}}, "Open_Palm") == {"Victory": {"skill": "wave", "params": {}}}
    commands = {"Closed_Fist": {"skill": "wave", "params": {"path": [1, 2]}}}
    tracker = SignTracker({**CFG, "commands": commands})
    commands["Closed_Fist"]["params"]["path"].append(3)
    reports = []
    for i in range(31):
        for report in tracker.update([FIST], i / 10):
            reports.append((report["kind"], list(report["params"]["path"])))
            report["params"]["path"].append("changed")  # nested, so a shallow copy would leak it
    assert reports == [("seen", [1, 2]), ("command", [1, 2])]
    assert tracker.commands["Closed_Fist"]["params"] == {"path": [1, 2]}


@pytest.mark.parametrize("repeat_s", [float("nan"), float("inf"), "often"])
def test_the_stop_signs_repeat_is_a_finite_number(repeat_s):
    with pytest.raises(ValueError, match="palm.repeat_s"):
        SignTracker({**CFG, "palm": {**CFG["palm"], "repeat_s": repeat_s}})


@pytest.mark.parametrize("key", ["hold_s", "seen_s", "grace_s", "release_s", "cooldown_s", "min_area"])
@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), None])
def test_a_time_or_an_area_out_of_range_is_refused_by_name(key, value):
    with pytest.raises(ValueError, match=key):
        SignTracker({**CFG, key: value})


def test_an_area_above_the_whole_image_and_a_negative_repeat_are_refused():
    with pytest.raises(ValueError, match="min_area"):
        SignTracker({**CFG, "min_area": 5})
    with pytest.raises(ValueError, match="palm.repeat_s"):
        SignTracker({**CFG, "palm": {**CFG["palm"], "repeat_s": -1}})
