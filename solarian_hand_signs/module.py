"""The hand signs, from HandSignSkill on the robot to the controller.

A skill cannot emit events, and a hand sign is the controller's to act on: it
decides which tool to start, so preemption and the agent's bookkeeping stay
right. HandSignSkill sends :attr:`HandSignAction.REPORT` here and this module
emits it as :attr:`HandSignEvent.HAND_SIGN`.
"""

from __future__ import annotations

from solarian.core.action import ModuleAction, action_handler
from solarian.core.clock_sync import is_synced, synced_time
from solarian.core.execution import ExecutionMode
from solarian.core.module import Module

from solarian_hand_signs.action import HandSignAction
from solarian_hand_signs.event import HandSignEvent


class SignsModule(Module):
    """No hardware: it turns each hand sign HandSignSkill reports into an event."""

    kind = "signs"
    default_config = {"frequency": 20.0}
    execution_mode = ExecutionMode.INLINE
    events = (HandSignEvent.HAND_SIGN,)

    def control_step(self):
        """Nothing to drive or read: the work is in the action handler."""

    @action_handler(HandSignAction.REPORT)
    def _handle_report(self, action: ModuleAction, t_now: float) -> bool:
        data = dict(action.params)
        # The event is stamped with this computer's own clock, which may be far off the controller's.
        if is_synced():
            data["sent_at"] = synced_time()
        self.emit(HandSignEvent.HAND_SIGN, **data)
        return True
