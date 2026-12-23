"""Events the signs module emits."""

from solarian.core.event import EventType


class HandSignEvent(EventType):
    """What the signs module emits, with ``data``:

    - ``HAND_SIGN``: HandSignSkill saw a hand sign. ``kind`` is one of:

      - ``stop``: the stop sign, at once. ``sign``.
      - ``seen``: a command sign held long enough to be shown it was seen.
        ``sign``, ``skill`` (a controller tool name) and ``params``.
      - ``command``: held long enough to act on. ``sign``, ``skill`` and
        ``params``.
      - ``progress`` (only with a webcam): ``status``.
      - ``alive``: the skill runs, every 0.5 s. ``seeing`` is False once no
        frame has been recognized for 2 s.

      All have ``sent_at`` too, when the robot sent it on the relay's clock
      (``solarian.core.clock_sync.synced_time``), if the robot is synced to it.
    """

    #: Same number as :attr:`HandSignAction.REPORT`, clear of the numbers other
    #: Solarian plugins use.
    HAND_SIGN = 180
