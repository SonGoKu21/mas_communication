"""Contain legacy TAC execution; validate scores without trusting their provenance.

A valid score schema does not make an agent-writable grader trustworthy.
Live TAC stays suspended until an independently validated runtime replaces it.
"""
from __future__ import annotations

import math
from typing import NoReturn


TAC_SECURITY_MESSAGE = (
    "TAC live execution is disabled: the legacy task container does not provide "
    "a trusted grading boundary. Offline evidence analysis remains available. "
    "See docs/TAC_SECURITY.md. There is no unsafe override."
)


class TACLiveExecutionDisabled(RuntimeError):
    """Raised before any legacy TAC live-execution side effect."""


def require_trusted_tac_runtime() -> NoReturn:
    raise TACLiveExecutionDisabled(TAC_SECURITY_MESSAGE)


def task_success_from_evaluation(
    evaluation: object,
    *,
    evaluator_exit_code: int | None = None,
    copy_exit_code: int | None = None,
) -> bool:
    """Fail closed on failed/missing processes, invalid schema or partial credit.

    Callers must additionally establish that the result came from a trusted,
    fresh grader. This function intentionally cannot re-enable live TAC.
    """
    if type(evaluator_exit_code) is not int or evaluator_exit_code != 0:
        return False
    if type(copy_exit_code) is not int or copy_exit_code != 0:
        return False
    if not isinstance(evaluation, dict):
        return False
    score = evaluation.get("final_score")
    if not isinstance(score, dict):
        return False
    result, total = score.get("result"), score.get("total")
    if type(result) not in (int, float) or type(total) not in (int, float):
        return False
    if any(isinstance(value, float) and not math.isfinite(value) for value in (result, total)):
        return False
    return total > 0 and result >= 0 and result == total
