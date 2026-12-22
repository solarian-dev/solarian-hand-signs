"""Action types the signs module handles."""

from solarian.core.action import ActionType


class HandSignAction(ActionType):
    #: A hand sign HandSignSkill saw, for the signs module to report as
    #: :attr:`HandSignEvent.HAND_SIGN`; ``params`` are that event's data.
    #: Clear of the numbers other Solarian plugins use, such as solarian-agibot's
    #: 160s and solarian-voice's 170s.
    REPORT = 180
