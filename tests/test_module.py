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


def test_the_signs_module_declares_its_kind_and_defaults():
    from solarian.core.execution import ExecutionMode

    assert SignsModule.kind == "signs"
    assert SignsModule.execution_mode == ExecutionMode.INLINE
    assert SignsModule.default_config == {"frequency": 20.0}
