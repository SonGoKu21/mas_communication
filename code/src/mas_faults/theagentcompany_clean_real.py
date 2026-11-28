"""TheAgentCompany baseline entry point using isolated execution and grading."""
from __future__ import annotations

def main() -> None:
    from mas_faults.tac.experiments import main as isolated_main
    isolated_main(mode="baseline")


if __name__ == "__main__":
    main()
