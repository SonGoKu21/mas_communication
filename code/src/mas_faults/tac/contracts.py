"""Pure validation at the TAC controller's trust boundaries."""
from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import json
import math
from pathlib import Path, PurePosixPath
import posixpath
import re
import tarfile
from typing import BinaryIO


class TACError(RuntimeError):
    """An environment, isolation, provenance or grading failure."""


def commit_image_id(output: bytes) -> str:
    matches=re.findall(r"^sha256:[0-9a-f]{64}$",output.decode(errors="replace"),re.MULTILINE)
    if len(matches)!=1:
        raise TACError("Docker commit did not return one valid image ID")
    return matches[0]


@dataclass(frozen=True)
class TaskProfile:
    task: str
    grader_sha256: str
    dependencies: tuple[str, ...]
    probes: tuple[tuple[str, ...], ...]


def load_profile(task: str) -> TaskProfile:
    if not isinstance(task, str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,79}", task):
        raise TACError("invalid TAC task name")
    data = json.loads(Path(__file__).with_name("profiles.json").read_text())
    item = data["tasks"].get(task)
    if item is None:
        raise TACError(f"TAC task has no reviewed isolation profile: {task}")
    return TaskProfile(task, item["grader_sha256"], tuple(item["dependencies"]),
                       tuple(tuple(command) for command in item["probes"]))


def validate_workspace_archive(stream: BinaryIO, *, max_bytes: int = 2 << 30,
                               max_files: int = 200_000) -> int:
    """Validate, do not extract, an agent-controlled workspace tar stream."""
    total = count = 0
    seen: set[str] = set()
    links: set[str] = set()
    try:
        with tarfile.open(fileobj=stream, mode="r|*") as archive:
            for item in archive:
                path = PurePosixPath(item.name)
                if path.is_absolute() or ".." in path.parts or "\x00" in item.name:
                    raise TACError("unsafe workspace archive path")
                name = str(path)
                if name == "." and item.isdir():
                    continue
                if not name or name == "." or name in seen:
                    raise TACError("duplicate/empty workspace archive path")
                seen.add(name)
                count += 1
                if count > max_files or not (item.isdir() or item.isfile() or item.issym()):
                    raise TACError("unsupported workspace archive entry")
                if item.issym():
                    links.add(name)
                    target = posixpath.normpath(posixpath.join(str(path.parent), item.linkname))
                    # Lexical normalization alone is insufficient: a -> '.'
                    # followed by a/../utils resolves outside /workspace in the
                    # kernel. Disallow parent traversal in every link target,
                    # including otherwise-local links, so chains cannot escape.
                    if (not item.linkname or item.linkname.startswith("/") or
                            ".." in PurePosixPath(item.linkname).parts or
                            target == ".." or target.startswith("../")):
                        raise TACError("workspace symlink escapes archive")
                if item.size < 0:
                    raise TACError("invalid workspace entry size")
                total += item.size
                if total > max_bytes:
                    raise TACError("workspace archive exceeds size limit")
        for name in seen:
            if any(str(parent) in links for parent in PurePosixPath(name).parents):
                raise TACError("workspace archive extracts through a symlink")
    except (tarfile.TarError, OSError, ValueError) as error:
        raise TACError("invalid workspace archive") from error
    return count


def proxy_target(host: str, port: int, allowed: tuple[str, ...] | list[str],
                 addresses: list[str]) -> str:
    """Resolve once, reject mixed/private answers, and return the pinned IP."""
    if not isinstance(host, str) or not re.fullmatch(r"[A-Za-z0-9.-]+", host):
        raise TACError("invalid proxy hostname")
    hostname = host.lower().removesuffix(".")
    if hostname not in {name.lower().removesuffix(".") for name in allowed} or port not in (80, 443):
        raise TACError("proxy destination is not allowlisted")
    if not addresses:
        raise TACError("proxy destination has no address")
    for value in addresses:
        try:
            address = ipaddress.ip_address(value)
        except ValueError as error:
            raise TACError("invalid proxy DNS response") from error
        mapped = getattr(address, "ipv4_mapped", None)
        if not address.is_global or address.is_multicast or (mapped and not mapped.is_global):
            raise TACError("proxy destination is not a public address")
    return addresses[0]


def accept_grade(envelope: object, expected: dict[str, str], exit_code: int | None) -> dict:
    if type(exit_code) is not int or exit_code != 0:
        raise TACError("trusted evaluator did not exit successfully")
    if not isinstance(envelope, dict) or envelope.get("kind") != "result":
        raise TACError("missing trusted grade result")
    if any(envelope.get(key) != value for key, value in expected.items()):
        raise TACError("grade belongs to another run/task/image/channel")
    evaluation = envelope.get("evaluation")
    if not isinstance(evaluation, dict):
        raise TACError("malformed grade")
    checkpoints, score = evaluation.get("checkpoints"), evaluation.get("final_score")
    if not isinstance(checkpoints, list) or not checkpoints or not isinstance(score, dict):
        raise TACError("grade has no checkpoints")
    total = 0
    for checkpoint in checkpoints:
        if not isinstance(checkpoint, dict):
            raise TACError("invalid checkpoint")
        weight, result = checkpoint.get("total"), checkpoint.get("result")
        # Official Checkpoint serializes booleans as checkpoint results.
        if type(weight) is not int or weight < 0 or type(result) not in (int, bool) or not 0 <= result <= weight:
            raise TACError("invalid checkpoint score")
        total += weight
    value, weight = score.get("result"), score.get("total")
    if type(value) not in (int, float) or type(weight) not in (int, float):
        raise TACError("invalid final score types")
    if any(isinstance(v, float) and not math.isfinite(v) for v in (value, weight)):
        raise TACError("non-finite final score")
    if weight != total or weight <= 0 or not 0 <= value <= weight:
        raise TACError("invalid final score bounds")
    return evaluation
