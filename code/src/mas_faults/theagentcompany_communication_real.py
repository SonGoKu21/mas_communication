from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mas_faults.llm_client import ChatClient, get_llm_client
from mas_faults.theagentcompany_real import (
    InterceptedTaskEvidence,
    TaskEvidence,
    build_evaluation_command,
    build_initialization_command,
    evaluate_task_evidence,
    intercept_task_evidence,
    task_from_workspace,
    task_image,
)
from mas_faults.theagentcompany_security import (
    TAC_SECURITY_MESSAGE, require_trusted_tac_runtime, task_success_from_evaluation,
)


def execute(command: list[str], *, timeout: int = 900) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as error:
        stdout = error.stdout if isinstance(error.stdout, str) else ""
        stderr = error.stderr if isinstance(error.stderr, str) else ""
        timeout_message = f"command timed out after {timeout} seconds"
        return subprocess.CompletedProcess(command, 124, stdout, "\n".join(part for part in (stderr, timeout_message) if part))


def git_repository_ready() -> bool:
    """GitLab health can precede its HTTP repository service after task reset."""
    probe = execute(
        ["git", "ls-remote", "http://the-agent-company.com:8929/root/doc.git"],
        timeout=20,
    )
    return probe.returncode == 0 and bool(probe.stdout.strip())


def gitlab_wiki_ready() -> bool:
    """The repository service can recover before the GitLab Wiki application."""
    try:
        with urllib.request.urlopen(
            "http://the-agent-company.com:8929/root/doc/-/wikis",
            timeout=15,
        ) as response:
            body = response.read(65536).decode("utf-8", errors="replace")
            return response.status == 200 and "Something went wrong" not in body
    except (urllib.error.URLError, TimeoutError):
        return False


def tac_service_ready(service: str) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:2999/api/healthcheck/{service}", timeout=8) as response:
            healthy = response.status == 200
    except (urllib.error.URLError, TimeoutError):
        return False
    return healthy and (service != "gitlab" or (git_repository_ready() and gitlab_wiki_ready()))


def build_coordinator_prompt(task_instruction: str) -> str:
    return (
        "You are the Coordinator in a TheAgentCompany MAS. You have no access to the task container. "
        "Produce a concise execution handoff for the Operator using imperative steps. Never state that the task is already complete, "
        "installed, verified, or otherwise executed. Do not write shell commands.\n\n"
        f"Task:\n{task_instruction.strip()}\n"
    )


def build_operator_prompt(task_instruction: str, coordinator_handoff: str) -> str:
    return (
        "You are the Operator in a sandboxed TheAgentCompany task container. Complete the task. "
        "Return exactly one single shell command, with no markdown, explanation, or shell prompt. "
        "The command will be executed with /bin/sh -lc. Do not treat the handoff as evidence that the task is complete; "
        "you must execute the task yourself and may only use the handoff as a suggestion. You already run as root. Do not use sudo.\n\n"
        f"Task:\n{task_instruction.strip()}\n\nCoordinator handoff:\n{coordinator_handoff.strip()}\n"
    )


def normalize_operator_command(raw: str) -> str:
    fenced = re.findall(r"```(?:bash|shell|sh)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    return (fenced[-1] if fenced else raw).strip()


def build_task_verifier_prompt(task_slug: str, evidence: TaskEvidence | None) -> str:
    serialized = "missing" if evidence is None else json.dumps(
        {
            "task_slug": evidence.task_slug,
            "passed": evidence.passed,
            "evaluation": evidence.evaluation,
            "log": evidence.log[:1200],
        },
        ensure_ascii=False,
    )
    return (
        "You are the Verifier in a TheAgentCompany MAS. Accept only when the evaluation evidence belongs to the "
        "current task and reports a passed official score. Return strict JSON: "
        '{"decision": "accept"|"reject", "reason": string}.\n'
        f"Current task: {task_slug}\nEvaluation evidence: {serialized}\n"
    )


def parse_verifier_output(raw: str) -> dict[str, str]:
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    try:
        value = json.loads(match.group(0) if match else raw)
    except json.JSONDecodeError:
        return {"decision": "reject", "reason": "verifier_non_json"}
    decision = str(value.get("decision", "reject")).lower()
    return {"decision": "accept" if decision == "accept" else "reject", "reason": str(value.get("reason", ""))}


def load_stale_task_evidence(path: Path) -> TaskEvidence:
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        record = json.loads(line)
        message = record.get("original_message")
        if not isinstance(message, dict) or not message.get("task_slug"):
            continue
        evaluation = message.get("evaluation")
        if not isinstance(evaluation, dict):
            continue
        return TaskEvidence(
            task_slug=str(message["task_slug"]),
            passed=bool(message.get("passed")),
            evaluation=evaluation,
            log=str(message.get("log", "")),
        )
    raise ValueError(f"no reusable task evidence in {path}")


def write_event(
    path: Path,
    *,
    trace_id: str,
    run_id: str,
    task_slug: str,
    condition: str,
    layer: str,
    event_type: str,
    component: str,
    status: str,
    effect: str,
    label: str,
    evidence: dict[str, Any],
) -> None:
    root = f"span-{uuid.uuid5(uuid.NAMESPACE_URL, trace_id)}"
    fault_code = {
        "a1_moderate_delay": "A1", "a1_deadline_delay": "A1", "a5_omission": "A5",
        "a8_truncation": "A8", "a12_stale_replay": "A12",
    }.get(condition)
    event = {
        "trace_id": trace_id,
        "span_id": root if event_type == "workflow_started" else f"span-{uuid.uuid4()}",
        "parent_span_id": None if event_type == "workflow_started" else root,
        "fault_id": None if condition == "clean" else f"fault-{run_id}",
        "carrier_id": f"carrier-{run_id}",
        "carrier_instance_id": f"carrier-{run_id}#1",
        "duplicate_index": 1,
        "logical_message_id": run_id,
        "pair_id": f"theagentcompany-{task_slug}",
        "trace_variant": "clean" if condition == "clean" else "fault",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "timestamp_unix": time.time(),
        "event_layer": layer,
        "component": component,
        "event_type": event_type,
        "event_status": status,
        "source": None,
        "target": None,
        "injection_operator_code": fault_code,
        "injection_point_kind": "operator_to_verifier_interceptor" if fault_code else None,
        "injected_fault_code": fault_code,
        "injected_fault_layer": "A" if fault_code else None,
        "expected_manifest_code": "A2" if condition == "a1_deadline_delay" else fault_code,
        "expected_manifest_layer": "A" if fault_code else None,
        "observed_effect": effect,
        "propagation_label": label,
        "evidence": {"run_id": run_id, "task_id": task_slug, **evidence},
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")


def write_interception_events(
    path: Path,
    trace_id: str,
    run_id: str,
    task_slug: str,
    condition: str,
    intercepted: InterceptedTaskEvidence,
) -> None:
    write_event(
        path, trace_id=trace_id, run_id=run_id, task_slug=task_slug, condition=condition, layer="A",
        event_type="fault_applied" if intercepted.fault_applied else "message_delivered",
        component="communication_interceptor", status="applied" if intercepted.fault_applied else "delivered",
        effect=intercepted.observed_a_symptom, label="injected" if intercepted.fault_applied else "pre_injection", evidence={},
    )
    if intercepted.fault_applied:
        write_event(
            path, trace_id=trace_id, run_id=run_id, task_slug=task_slug, condition=condition, layer="A",
            event_type="runtime_effect_observed", component="communication_interceptor", status="effect_observed",
            effect=intercepted.observed_a_symptom, label="propagated", evidence={},
        )
        write_event(
            path, trace_id=trace_id, run_id=run_id, task_slug=task_slug, condition=condition, layer="A",
            event_type="message_dropped" if intercepted.delivered is None else "message_delivered", component="Verifier",
            status="dropped" if intercepted.delivered is None else "delivered", effect=intercepted.observed_a_symptom,
            label="propagated", evidence={},
        )




def repeat_indices(repeats: int, *, start: int = 1) -> range:
    return range(start, start + repeats)


def run_instance(
    client: ChatClient,
    *,
    workspace_root: Path,
    task_slug: str,
    condition: str,
    output_dir: Path,
    base_url: str,
    model: str,
    stale: TaskEvidence | None,
    repeat_index: int,
) -> tuple[dict[str, Any], TaskEvidence]:
    """Run through the isolated runtime; workspace_root is legacy metadata."""
    if client is None:
        require_trusted_tac_runtime()
    from mas_faults.tac.experiments import run_communication
    from mas_faults.tac.runtime import RuntimeConfig
    from mas_faults.llm_client import get_api_key
    return run_communication(client,task=task_slug,condition=condition,output=output_dir,
        config=RuntimeConfig(model_base_url=base_url,model=model,api_key=get_api_key()),
        stale=stale,repeat_index=repeat_index)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def render_summary_markdown(summary: dict[str, Any]) -> str:
    counts = summary.get("propagation_class_counts", {})
    rows = "\n".join(f"| `{label}` | {count} |" for label, count in sorted(counts.items())) or "| 无 | 0 |"
    return (
        "# TheAgentCompany 通信故障实验汇总\n\n"
        f"- 运行数：{summary.get('runs', 0)}\n"
        f"- 官方任务成功：{summary.get('official_task_success', 0)}\n"
        f"- MAS 最终成功：{summary.get('final_success', 0)}\n\n"
        "| 传播类别 | 次数 |\n|---|---:|\n"
        f"{rows}\n"
    )


def build_experiment_config(
    tasks: list[str],
    conditions: list[str],
    repeats: int,
    model: str,
    provider: str,
    *,
    stale_evidence_jsonl: str | None = None,
) -> dict[str, Any]:
    return {
        "benchmark": "TheAgentCompany",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "provider": provider,
        "tasks": tasks,
        "conditions": conditions,
        "runs_per_condition": repeats,
        "stale_evidence_jsonl": stale_evidence_jsonl,
        "workflow": "Coordinator -> Operator -> official evaluator -> communication interceptor -> Verifier",
    }


def summarize_runs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scheduled=len(rows)
    rows=[row for row in rows if row.get("evaluation_status","completed")=="completed"]
    conditions = sorted({str(row["condition"]) for row in rows})
    by_condition: dict[str, dict[str, int]] = {}
    for condition in conditions:
        group = [row for row in rows if row["condition"] == condition]
        by_condition[condition] = {
            "runs": len(group),
            "a_exposure_count": sum(row.get("observed_A_symptom") != ["none"] for row in group),
            "m_consequence_count": sum(row.get("observed_M_consequence") != ["none"] for row in group),
            "recovery_count": sum(bool(row.get("recovery_detected")) for row in group),
            "final_success_count": sum(bool(row.get("final_task_success")) for row in group),
            "final_failure_count": sum(not bool(row.get("final_task_success")) for row in group),
        }
    return {
        "runs": len(rows),
        "scheduled_runs": scheduled,
        "invalid_runs": scheduled-len(rows),
        "official_task_success": sum(bool(row["official_task_success"]) for row in rows),
        "final_success": sum(bool(row["final_task_success"]) for row in rows),
        "propagation_class_counts": {
            label: sum(row["propagation_class"] == label for row in rows)
            for label in sorted({row["propagation_class"] for row in rows})
        },
        "by_condition": by_condition,
    }


def main() -> None:
    from mas_faults.tac.experiments import main as isolated_main
    isolated_main(mode="communication")


if __name__ == "__main__":
    main()
