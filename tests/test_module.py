import time

from solarian.core import clock_sync
from solarian.core.action import ModuleAction

from solarian_hand_signs.action import HandSignAction
from solarian_hand_signs.event import HandSignEvent
from solarian_hand_signs.module import SignsModule


def test_the_signs_module_emits_each_report_as_an_event():
    module = SignsModule.__new__(SignsModule)
    emitted = []
    module.emit = lambda event_type, **data: emitted.append((event_type, data))

    report = {"kind": "command", "sign": "Thumb_Up", "skill": "posture", "params": {"posture": "stand_up"}}
    assert module._handle_report(ModuleAction(action_type=HandSignAction.REPORT, params=report), 0.0) is True
    assert emitted == [(HandSignEvent.HAND_SIGN, report)]
    assert SignsModule.events == (HandSignEvent.HAND_SIGN,)


def test_a_synced_robot_adds_when_it_sent_each_report_on_the_relays_clock(monkeypatch):
    module = SignsModule.__new__(SignsModule)
    emitted = []
    module.emit = lambda event_type, **data: emitted.append(data)
    report = {"kind": "stop", "sign": "Open_Palm"}
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    clock_sync.set_offset(-5.0)  # this robot's own clock is 5 s ahead of the relay's
    try:
        module._handle_report(ModuleAction(action_type=HandSignAction.REPORT, params=report), 0.0)
    finally:
        clock_sync.reset_offset()
    assert emitted == [{"kind": "stop", "sign": "Open_Palm", "sent_at": 995.0}]


def test_the_signs_module_declares_its_kind_and_defaults():
    from solarian.core.execution import ExecutionMode

    assert SignsModule.kind == "signs"
    assert SignsModule.execution_mode == ExecutionMode.INLINE
    assert SignsModule.default_config == {"frequency": 20.0}
