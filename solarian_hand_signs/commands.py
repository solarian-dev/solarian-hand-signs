"""A controller mixin that obeys the hand signs."""

import logging
import math
import time

from solarian.core.clock_sync import is_synced, synced_time
from solarian.core.event import Event, event_handler
from solarian.core.skill import SkillStatus

from solarian_hand_signs.event import HandSignEvent

logger = logging.getLogger(__name__)

#: s between two calls of ``watch_hand_signs`` past which reports may have been missed.
WATCH_GAP_S = 1.0


class SignCommands:
    """Starts the tool each sign is mapped to, and stops on the stop sign.

    List it before ``Controller`` in the bases, declare a tool named
    :attr:`hand_sign_tool` and call :meth:`watch_hand_signs` on every control
    step::

        class MyController(SignCommands, Controller):
            def control_step(self):
                self.watch_hand_signs()
                return super().control_step()

    A robot that can coast must override :meth:`on_hand_sign_stop`.
    """

    #: The controller tool that runs the hand-sign skill.
    hand_sign_tool = "hand_sign"
    #: A ``seen`` or ``command`` older than this counts as busy.
    hand_sign_max_age_s = 0.8
    #: The wait between restarts of the hand-sign skill: it doubles from the
    #: first value up to the second, and starts over once the skill has been
    #: up for ``hand_sign_settled_s``. Keep that well over the 10 s a webcam has
    #: for its first frame, or one that never gives any is reopened without end.
    hand_sign_retry_s = 2.0
    hand_sign_retry_max_s = 30.0
    hand_sign_settled_s = 20.0
    #: The hand signs count as lost this long after the skill's last sign of
    #: life, and one that gives none at all is then restarted. A start has
    #: longer: it loads a model, and a webcam has 10 s for its first frame.
    hand_sign_silent_s = 3.0
    hand_sign_first_s = 15.0

    # State. Immutable defaults and no __init__: a controller may be built
    # without running one.
    #: No restart before this monotonic time; 0 until the first start.
    hand_sign_retry_at = 0.0
    #: The next wait; None means ``hand_sign_retry_s``.
    _hand_sign_wait_s: float | None = None
    _hand_sign_up_since: float | None = None
    #: Whether the stop sign is known not to work; cleared by the next proof that it does.
    hand_signs_lost = False
    #: When the skill last reported, and last reported that it sees.
    _hand_sign_alive_at = -math.inf
    _hand_sign_seen_at = -math.inf
    _hand_sign_blind = False
    #: Whether the current run has shown that it sees.
    _hand_sign_proved = False
    #: Stopped on purpose, and no run has shown that it sees since.
    _hand_sign_stopped = False
    #: Until when nothing is lost yet, and until when the current run may be silent.
    _hand_sign_grace_until = -math.inf
    _hand_sign_run_until = -math.inf
    _hand_sign_watched_at = -math.inf
    _hand_sign_stop_asked = False
    #: The sign first seen while busy: its command must not fire once free.
    _blocked_sign: str | None = None
    _hand_sign_starting = False
    _hand_sign_source_warned = False

    def hand_sign_busy(self, event: Event) -> bool:
        """Whether to refuse this ``seen`` or ``command``. Never asked about a stop."""
        return False

    def on_hand_sign_stop(self, event: Event) -> None:
        """Obey the stop sign.

        This ends every other skill; it does not command a hold. A robot that
        can coast must override it to start its own stop tool.
        """
        # Before the stops: an agent told that its skill ended could start another.
        # No failure here may keep a skill running: the event host swallows an
        # exception, and the stop repeats only while the palm stays up.
        try:
            self._operator_took_over("stopped the robot with a hand sign")
        except Exception:
            logger.exception("Could not tell the agent about the stop sign; stopping the skills anyway")
        for name in list(self.running_skills):
            if not self._is_hand_sign_skill(name):
                try:
                    self.stop_skill(name, reason="stopped with a hand sign")
                except Exception:
                    logger.exception("The stop sign could not stop the skill '%s' cleanly", name)

    def start_hand_sign(self, sign: str, skill: str, params: dict) -> None:
        """Start the tool ``skill`` that ``sign`` is mapped to. Raise to refuse it."""
        self.start_tool(skill, **params)

    def on_hand_sign_progress(self, status: str) -> None:
        """Show what the skill sees; only a skill with its own webcam reports it."""

    def on_hand_signs_lost(self, reason: str) -> None:
        """The stop sign stopped working. Called once, until :meth:`on_hand_signs_back`.

        A robot moving because of a sign should stop here: whoever made it
        counts on the stop sign.
        """

    def on_hand_signs_back(self) -> None:
        """The stop sign works again."""

    def _operator_took_over(self, description: str) -> None:
        # The core calls this on every start, and the agent pauses on it.
        if not self._hand_sign_starting:
            super()._operator_took_over(description)

    @staticmethod
    def _hand_sign_age(event: Event) -> float:
        """s since the robot sent ``event``: on the relay's clock if both are synced to it, else on their own."""
        sent_at = event.data.get("sent_at")
        if sent_at is None or not is_synced():
            return time.time() - event.timestamp
        return synced_time() - sent_at

    def _is_hand_sign_skill(self, name: str) -> bool:
        # A controller may lack the tool, and no stop may fail over that.
        tool = self.tools.get(self.hand_sign_tool)
        return tool is not None and name == tool.skill.registry_name()

    def stop_skill(self, name: str, reason: str = "", status: SkillStatus = SkillStatus.STOPPED) -> None:
        # Stopping every skill stops this one too. Counted as a failed start,
        # a few in a row would leave the stop sign off for up to 30 s.
        if status is SkillStatus.STOPPED and name in self.running_skills and self._is_hand_sign_skill(name):
            self._hand_sign_wait_s = None
            now = time.monotonic()
            self.hand_sign_retry_at = min(self.hand_sign_retry_at, now)
            # Only for one that worked: stops close together must not hide a dead one.
            if now - self._hand_sign_seen_at < self.hand_sign_silent_s:
                self._hand_sign_grace_until = now + self.hand_sign_first_s
            # On the robot it takes a moment to end, and may still report.
            self._hand_sign_up_since = None
            self._hand_sign_proved = False
            self._hand_sign_stopped = True
        super().stop_skill(name, reason=reason, status=status)

    def watch_hand_signs(self, now_too: bool = False) -> None:
        """Start the hand-sign skill unless it runs: the stop sign must always work.

        A robot-side skill still stopping counts as running until the robot
        confirms its end. Restarts back off unless ``now_too`` or the
        controller stopped it itself. One that gives no sign of life is stopped
        and started again. Call it on every step, except while no report can
        arrive, such as with the robot's link down.
        """
        now = time.monotonic()
        # Not watched for a while, the first time included: silence until now says nothing about the skill.
        if now - self._hand_sign_watched_at > WATCH_GAP_S:
            self._hand_sign_grace_until = self._hand_sign_run_until = now + self.hand_sign_first_s
            self._hand_sign_blind = False
        self._hand_sign_watched_at = now
        name = self.tools[self.hand_sign_tool].skill.registry_name()
        if name in self.running_skills:
            if self._hand_sign_up_since is None:
                self._hand_sign_up_since = now
                self._hand_sign_run_until = now + self.hand_sign_first_s
                self._hand_sign_stop_asked = self._hand_sign_proved = False
            # A remote skill is listed as running before its setup has had a
            # chance to fail, so being listed is not enough.
            elif now - self._hand_sign_up_since >= self.hand_sign_settled_s:
                self._hand_sign_wait_s = None
            if (not self._hand_sign_stop_asked
                    and now >= max(self._hand_sign_run_until, self._hand_sign_alive_at + self.hand_sign_silent_s)):
                # Once per run: the core gives up on a stop the robot does not
                # confirm, counting from the last request.
                self._hand_sign_stop_asked = True
                logger.warning("The hand-sign skill gives no sign of life (the stop sign does not work): stopping it")
                # FAILED, so that its restart backs off.
                self.stop_skill(name, reason="it gave no sign of life", status=SkillStatus.FAILED)
        started = now >= self._hand_sign_grace_until
        if not self.hand_signs_lost and (
                (self._hand_sign_blind and (started or self._hand_sign_proved))
                or (started and now >= self._hand_sign_seen_at + self.hand_sign_silent_s)):
            self.hand_signs_lost = True
            reason = "it sees no image" if self._hand_sign_blind else "no sign of life from the hand-sign skill"
            logger.warning("The stop sign does not work: %s", reason)
            # A hook that fails must not end the controller, nor keep the skill from its restart.
            try:
                self.on_hand_signs_lost(reason)
            except Exception:
                logger.exception("on_hand_signs_lost failed; going on")
        if name in self.running_skills:
            return
        self._hand_sign_up_since = None
        if not now_too and now < self.hand_sign_retry_at:
            return
        if self.hand_sign_retry_at:
            logger.warning("The hand-sign skill is not running (the stop sign does not work): restarting it")
        wait = self.hand_sign_retry_s if self._hand_sign_wait_s is None else self._hand_sign_wait_s
        self.hand_sign_retry_at = now + wait
        self._hand_sign_wait_s = min(2 * wait, self.hand_sign_retry_max_s)
        self._hand_sign_starting = True
        try:
            self.start_tool(self.hand_sign_tool)
        finally:
            self._hand_sign_starting = False

    @event_handler(HandSignEvent.HAND_SIGN)
    def obey_hand_sign(self, event: Event) -> None:
        kind = event.data.get("kind")
        if kind == "progress":
            self.on_hand_sign_progress(event.data.get("status", ""))
            return
        # Ahead of every filter: a stop is obeyed stale, busy or from any source.
        if kind == "stop":
            self.on_hand_sign_stop(event)
            return
        if kind not in ("seen", "command", "alive"):
            return
        signs = self.tools[self.hand_sign_tool].params["signs"]
        if event.source != signs:
            if not self._hand_sign_source_warned:
                self._hand_sign_source_warned = True
                logger.warning("Ignoring hand signs from '%s': the tool '%s' reports to '%s'",
                               event.source, self.hand_sign_tool, signs)
            return
        if kind == "alive":
            # Whatever its age. The core delivers the robot's events in order, so an
            # old one never undoes a newer one, and a clock corrected after the sync
            # would have a working skill restarted over and over.
            if self._hand_sign_stop_asked:
                return
            now = self._hand_sign_alive_at = time.monotonic()
            self._hand_sign_blind = not event.data["seeing"]
            if not self._hand_sign_blind:
                self._hand_sign_seen_at = now
                # It has started. Not from the run's first second: that may be the previous run's last report.
                if self._hand_sign_up_since is not None and now - self._hand_sign_up_since > 1.0:
                    self._hand_sign_grace_until = self._hand_sign_run_until = -math.inf
                    self._hand_sign_proved = True
                    self._hand_sign_stopped = False
                if self.hand_signs_lost:
                    self.hand_signs_lost = False
                    logger.info("The stop sign works again")
                    self.on_hand_signs_back()
            return
        sign, skill = event.data["sign"], event.data["skill"]
        age = self._hand_sign_age(event)
        # Slightly negative: the clocks of two hosts agree only so far.
        busy = (self.hand_signs_lost or self._hand_sign_stop_asked or self._hand_sign_stopped
                or not -0.05 <= age <= self.hand_sign_max_age_s
                or self.hand_sign_busy(event))
        if kind == "seen":
            self._blocked_sign = sign if busy else None
            if not busy:
                logger.info("Hand sign: %s seen; keep holding it for %s", sign, skill)
            return
        blocked, self._blocked_sign = self._blocked_sign, None
        if busy or blocked == sign:
            logger.info("Hand sign %s ignored: busy, disabled or stale (%.2f s old)", sign, age)
            return
        logger.info("Hand sign: %s, %s", sign, skill)
        try:
            self.start_hand_sign(sign, skill, event.data["params"])
        except Exception as exc:
            logger.warning("Hand sign %s could not start '%s': %s: %s", sign, skill, type(exc).__name__, exc)
