"""Regressions for TAC containment; no Docker or LLM is used."""
import asyncio
import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from mas_faults.theagentcompany_real import (
    TheAgentCompanyTask, build_initialization_command, build_evaluation_command,
)


def load_communication():
    try:
        return importlib.import_module("mas_faults.theagentcompany_communication_real")
    except ImportError as exc:
        raise AssertionError(f"TAC security guard must import without optional live dependencies: {exc}") from exc


class IsolatedLiveExecutionTests(unittest.TestCase):
    def test_cli_modules_stop_before_models_containers_or_output_creation(self):
        # An unreviewed task must fail before models, Docker or output creation.
        for module in ("mas_faults.theagentcompany_clean_real", "mas_faults.theagentcompany_communication_real"):
            with self.subTest(module=module), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "not-created"
                env = {k: v for k, v in os.environ.items() if not k.startswith(("LLM_", "DEEPSEEK_"))}
                env["PYTHONDONTWRITEBYTECODE"] = "1"
                result = subprocess.run([sys.executable, "-S", "-m", module, "--task", "unreviewed-task", "--tasks", "unreviewed-task", "--output-dir", str(output)], env=env, capture_output=True, text=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("no reviewed isolation profile", result.stderr)
                self.assertFalse(output.exists())

    def test_direct_run_instance_stops_before_client_or_workspace_access(self):
        # No callable entry point may bypass the CLI gate.
        with self.assertRaisesRegex(RuntimeError, "TAC live execution is disabled"):
            load_communication().run_instance(None, workspace_root=Path("/missing-tac-assets"), task_slug="test", condition="clean", output_dir=Path("/missing-output"), base_url="http://127.0.0.1:8004", model="test", stale=None, repeat_index=1)

    def test_legacy_command_builders_cannot_reopen_same_container_grading(self):
        calls = [
            lambda: build_initialization_command(TheAgentCompanyTask("test", ()), "container", "http://127.0.0.1:8004", "test"),
            lambda: build_evaluation_command("container", "/tmp/trajectory.jsonl", "/tmp/evaluation.json"),
        ]
        for call in calls:
            with self.subTest(call=call), self.assertRaisesRegex(RuntimeError, "TAC live execution is disabled"):
                call()

    def test_direct_shell_tool_rejects_without_calling_docker(self):
        from mas_faults.theagentcompany_autogen_runtime import TACContainerTools
        calls = []
        def executor(command, timeout):
            calls.append(command)
            return subprocess.CompletedProcess(command, 0, "", "")
        with self.assertRaisesRegex(RuntimeError, "TAC live execution is disabled"):
            TACContainerTools("test", executor=executor).run_shell("true")
        self.assertEqual(calls, [])

    def test_operator_stops_before_any_model_call(self):
        from mas_faults.theagentcompany_autogen_runtime import run_operator_agent
        with self.assertRaisesRegex(RuntimeError, "TAC live execution is disabled"):
            asyncio.run(run_operator_agent(model_client=None, task_instruction="test", coordinator_handoff="test", tools=None))

    def test_model_client_and_coordinator_cannot_start_suspended_live_work(self):
        from mas_faults.theagentcompany_autogen_runtime import create_autogen_model_client, run_coordinator_agent
        with self.assertRaisesRegex(RuntimeError, "TAC live execution is disabled"):
            create_autogen_model_client()
        with self.assertRaisesRegex(RuntimeError, "TAC live execution is disabled"):
            asyncio.run(run_coordinator_agent(model_client=None, task_instruction="test"))


class EvaluationAcceptanceTests(unittest.TestCase):
    def accepted(self, value, evaluator=0, copied=0):
        return load_communication().task_success_from_evaluation(value, evaluator_exit_code=evaluator, copy_exit_code=copied)

    def test_failed_missing_or_boolean_exit_status_rejects_forged_full_credit(self):
        full = {"final_score": {"result": 2, "total": 2}}
        for status in (None, 1, 124, -9, False, True, "0"):
            with self.subTest(evaluator=status):
                self.assertFalse(self.accepted(full, evaluator=status))
            with self.subTest(copy=status):
                self.assertFalse(self.accepted(full, copied=status))
        self.assertFalse(load_communication().task_success_from_evaluation(full))

    def test_valid_full_credit_is_required_not_truthiness_or_partial_credit(self):
        for score, expected in [
            ({"result": 2, "total": 2}, True),
            ({"result": 0, "total": 2}, False),
            ({"result": 1, "total": 2}, False),
            ({"result": 2.0, "total": 2.0}, True),
            ({"result": 0, "total": 0}, False),
            ({"result": -1, "total": -1}, False),
            ({"result": 3, "total": 2}, False),
            ({"result": True, "total": 2}, False),
            ({"result": 1, "total": True}, False),
            ({"result": "2", "total": "2"}, False),
            ({"result": 2}, False),
            ({"result": float("inf"), "total": float("inf")}, False),
            ({"result": float("nan"), "total": 2}, False),
        ]:
            with self.subTest(score=score):
                self.assertEqual(self.accepted({"final_score": score}), expected)

    def test_malformed_output_fails_closed(self):
        for output in (None, [], "passed", {}, {"final_score": []}, {"final_score": None}):
            with self.subTest(output=output):
                self.assertFalse(self.accepted(output))


if __name__ == "__main__":
    unittest.main()
