"""Suspended legacy TheAgentCompany live baseline entry point.

Archived task evidence remains supported by mas_faults.theagentcompany_real.
"""
from __future__ import annotations

from mas_faults.theagentcompany_security import TAC_SECURITY_MESSAGE


def main() -> None:
    raise SystemExit(TAC_SECURITY_MESSAGE)


if __name__ == "__main__":
    main()
