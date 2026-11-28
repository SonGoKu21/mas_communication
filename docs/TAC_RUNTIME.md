# Running TAC experiments

Use Linux with Docker, Python 3.11+, and the dependencies in `code/requirements.txt`. Build the trusted network helper from the repository root:

```sh
docker build -f code/docker/tac-infrastructure.Dockerfile -t mas-tac-infra:20261128 code
docker pull ghcr.io/theagentcompany/sde-install-go-image:1.0.0
docker pull ghcr.io/theagentcompany/sde-install-openjdk-image:1.0.0
docker pull ghcr.io/theagentcompany/ds-find-meeting-spreadsheet-image:1.0.0
```

The infrastructure image contains Python and firewall tools; it is separate from the official task image. Task agents and graders never use host networking. Runtime code is copied from this checkout into trusted helpers on each run.

For an existing local model:

```sh
cd code
export PYTHONPATH=src:.
export LLM_DISABLE_THINKING=1
export LLM_MAX_TOKENS=2048
python -m mas_faults.theagentcompany_clean_real \
  --task sde-install-go --base-url http://127.0.0.1:8004 \
  --model Qwen/Qwen3-8B --output-dir /data/tac-baseline-new
python -m mas_faults.theagentcompany_communication_real \
  --tasks sde-install-openjdk --conditions clean a5_omission \
  --repeats 1 --max-tool-iterations 32 --tool-protocol json \
  --base-url http://127.0.0.1:8004 --model Qwen/Qwen3-8B \
  --output-dir /data/tac-mas-new
```

Choose a fresh output directory; existing directories are rejected to preserve data. Localhost model endpoints can use the local placeholder key. Remote providers require `LLM_API_KEY`; existing provider/base/model environment configuration also works. Never put keys in source or command-line arguments.

Native tool calling is the default. `--tool-protocol json` supplies explicit tool schemas and converts model JSON into registered tool calls for endpoints without native tool calling enabled. This does not require restarting an existing vLLM service. Record the protocol as part of experiment configuration. Model quality still affects task success.

`--service-host` selects the dedicated benchmark service host reached by fixed relays. Provision official dependencies and snapshots before running service tasks. Reset-backed tasks sharing services must run sequentially. `--workspace-root` is accepted for older scripts but no longer supplies grader code. Unreviewed tasks and changed evaluator hashes fail closed. The direct module `mas_faults.tac.experiments --mode baseline|communication` exposes the same runtime.

Only on hosts blocking Docker same-bridge forwarding, add `--manage-bridge-forwarding`; this requires passwordless sudo for the scoped iptables rule. No global daemon/firewall reconfiguration is performed.

Outputs retain trajectories, official evaluation, causal events, JSONL/CSV rows and summary fields. Each session also records image IDs, grader hash, probe count, accepted grades and cleanup errors in `tac-isolation-audit.json`. Environment/grading errors have `evaluation_status=error`, null outcomes and an `invalid_runs` count; the CLI exits nonzero when invalid runs occur. A completed task with score 0 is a valid task failure.

## Validation

Pure boundary and legacy-bypass regressions need no SDKs, credentials or Docker:

```sh
PYTHONPATH=src:. python -S -m unittest discover -s tests -p 'test_tac_*.py' -v
PYTHONPATH=src:. python -S -m unittest discover -s tests -p 'test_theagentcompany_*.py' -v
```

Run the actual official-image regressions explicitly on a disposable Linux test host:

```sh
MAS_TAC_DOCKER_TESTS=1 MAS_TAC_TEST_OUTPUT=/data/tac-checks \
  PYTHONPATH=src:. python integration/tac_isolation_check.py
```

Create the output parent first. Set `MAS_TAC_MANAGE_FORWARDING=1` only when needed. Add `MAS_TAC_MODEL_TESTS=1` to test the trusted relay against the local Qwen endpoint above. The workspace test binds a disposable fixture on 127.0.0.2:8092 and skips official ownCloud reset; it tests artifact grading and relay isolation, not a complete ownCloud deployment. Logs and evidence directories are retained.

The full offline suite remains `PYTHONPATH=src:. python -m pytest -q`. See [security boundaries](TAC_SECURITY.md) and the root `VALIDATION.md` for tested scope.
