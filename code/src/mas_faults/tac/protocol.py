"""Private, bounded Docker-attached grading channel; never an agent endpoint."""
from __future__ import annotations
import json
from .contracts import TACError

MAX_FRAME = 1_048_576


def decode_frame(raw: bytes, identity: dict[str, str]) -> dict:
    if len(raw) > MAX_FRAME:
        raise TACError("grading frame exceeds limit")
    try:
        frame = json.loads(raw)
    except (ValueError, UnicodeError) as error:
        raise TACError("invalid grading frame") from error
    if not isinstance(frame,dict) or any(frame.get(k) != v for k,v in identity.items()):
        raise TACError("unbound grading frame")
    return frame


def probe_command(frame: dict, allowed: tuple[tuple[str,...],...]) -> list[str]:
    operation = frame.get("operation")
    if operation == "run" and isinstance(frame.get("command"),list):
        command = frame["command"]
        if tuple(command) in allowed:
            return command
    if operation == "which" and frame.get("executable") in {x[0] for x in allowed}:
        return ["/bin/bash","-lc",'command -v "$1"',"bash",frame["executable"]]
    raise TACError("grader requested an unreviewed task command")
