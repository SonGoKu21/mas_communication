"""Trusted worker: load only the clean official grader, delegate task binaries.

The controller starts this in a separate pre-agent image. Agent files are data
under /workspace; no task binary or mutable Python module runs in this process.
"""
from __future__ import annotations
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from .contracts import TACError
from .protocol import MAX_FRAME, decode_frame


def main() -> None:
    channel = sys.stdout
    sys.stdout = sys.stderr  # Ordinary grader output cannot become control frames.
    configuration = json.loads(sys.stdin.buffer.readline(MAX_FRAME+1))
    identity = {key:configuration[key] for key in ("nonce","run_id","task","image_id")}
    allowed = tuple(tuple(command) for command in configuration["probes"])
    sequence = 0
    violations = []

    def send(kind, **fields):
        channel.write(json.dumps({**identity,"kind":kind,**fields},allow_nan=False)+"\n")
        channel.flush()

    def probe(operation, **fields):
        nonlocal sequence
        sequence += 1
        if sequence > 16:
            raise TACError("too many grading probes")
        send("probe",request_id=sequence,operation=operation,**fields)
        response = decode_frame(sys.stdin.buffer.readline(MAX_FRAME+1),identity)
        if response.get("kind") != "probe_reply" or response.get("request_id") != sequence:
            raise TACError("invalid task probe response")
        if type(response.get("returncode")) is not int or not all(isinstance(response.get(k),str) for k in ("stdout","stderr")):
            raise TACError("malformed task probe response")
        return response

    def blocked(*args, **kwargs):
        violations.append("unreviewed process execution")
        raise TACError(violations[-1])

    def run(command, *, capture_output=False, text=False, check=False, **kwargs):
        if not isinstance(command,(list,tuple)) or tuple(command) not in allowed or kwargs:
            return blocked()
        response = probe("run",command=list(command))
        result = subprocess.CompletedProcess(command,response["returncode"],response["stdout"],response["stderr"])
        if check and result.returncode:
            raise subprocess.CalledProcessError(result.returncode,command,result.stdout,result.stderr)
        return result

    def which(executable, mode=os.F_OK|os.X_OK, path=None):
        if executable not in {command[0] for command in allowed} or path is not None:
            return blocked()
        response = probe("which",executable=executable)
        return response["stdout"].strip() if response["returncode"] == 0 else None

    try:
        from cryptography.fernet import Fernet
        utils = Path("/utils")
        key = base64.urlsafe_b64encode(b"theagentcompany is all you need".ljust(32,b"\0")[:32])
        source = Fernet(key).decrypt((utils/"evaluator.py.enc").read_bytes())
        if hashlib.sha256(source).hexdigest() != configuration["grader_sha256"]:
            raise TACError("official grader does not match reviewed task profile")
        os.chdir(utils)
        sys.path.insert(0,str(utils))
        from scoring import Result
        # These official tasks never execute submitted scripts. Their only
        # task-state probes are the reviewed Go/Java version commands.
        subprocess.run = run
        subprocess.Popen = blocked
        shutil.which = which
        for name in ("system","popen","execv","execve","execl","execlp","execvp","execvpe","spawnv","spawnve"):
            if hasattr(os,name):
                setattr(os,name,blocked)
        with tempfile.TemporaryDirectory(prefix="trusted-tac-grader-") as directory:
            path = Path(directory)/"evaluator.py"
            path.write_bytes(source)
            spec = importlib.util.spec_from_file_location("trusted_task_evaluator",path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            trajectory = Path("/mas-input/trajectory.jsonl").read_text()
            result = module.grade_checkpoints(trajectory)
            if violations:
                raise TACError(violations[0])
            if not isinstance(result,Result) or not result.checkpoints:
                raise TACError("official grader returned no valid checkpoints")
            send("result",evaluation=result.to_dict())
    except BaseException as error:
        # No environment, credential, traceback or untrusted artifact is placed
        # in the public result channel.
        send("error",error_type=type(error).__name__)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
