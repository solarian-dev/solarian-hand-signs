# Project notes for coding agents

AGENTS.md sends agents here. Solarian regenerates AGENTS.md and the skills, but
never touches this file, so write project-specific guidance here: which robot
this is, the hardware on the bench, conventions, things that went wrong before.

## solarian-hand-signs

Robot-agnostic hand-sign commands.
Signs only: nothing about voice belongs here.

- Hygiene: no IPs, serials, MACs, emails or Wi-Fi names in any file or commit
  message; example hosts are placeholders such as `rtsp://camera.local/stream`
  (tests/test_hygiene.py enforces it).
- Never push or create a release without the maintainer's OK: a release
  publishes to PyPI (`.github/workflows/publish.yml`).
- No `Co-Authored-By` trailer in commits.
- The package imports without `mediapipe`: no module of its own imports `cv2`
  or `mediapipe` at module level.
- Number 180 for both the action and the event. Other Solarian plugins use
  160-169 and 170-176: stay clear of them.
- `stop_sign` is configurable but mandatory and cannot be mapped; `None` is
  reserved (a hand with no gesture).
- `skill` in a mapping is a controller tool name, not a skill registry name.
