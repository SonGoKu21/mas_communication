# Public configuration

Run code commands from `code/` with `PYTHONPATH=src:.`. Experiment-specific runtimes use their own module paths as documented in the reproduction guide.

Provide credentials through environment variables or an untracked `.env` file. Never put credentials in experiment specifications or commits. The repository uses loopback endpoints, documentation addresses and generic `/opt/mas` or `/var/lib/mas` placeholders for external resources. Replace them through the relevant command-line arguments or environment configuration.

The Reddit recovery adapter requires `WEBARENA_ROOT` and the WebArena evaluator environment variables: `PLAYWRIGHT_BROWSERS_PATH`, `SHOPPING`, `SHOPPING_ADMIN`, `REDDIT`, `GITLAB`, `MAP`, `WIKIPEDIA`, and `HOMEPAGE`. Set `MAS_REDDIT_OUTPUT` to the intended output directory.

The fixtures under protection experiments are offline test inputs. Their historical admission metadata does not authorize a new execution. Live runs require a freshly validated local environment and matching source/configuration hashes.

Set `MAS_P3_OUTPUT` to the canonical output directory for the recovery-boundary experiment and pass the same path as `--output`. Resume uses the same directory and source/configuration hashes. The default is `code/results/recovery_boundary/`; experiment source directories cannot be used as outputs.

## TheAgentCompany live execution

The live TAC baseline and communication runners use the isolated runtime. Configure the model endpoint and model name through existing LLM environment settings or CLI flags; keep provider credentials in the controller environment. Task images never receive provider keys. Localhost model endpoints work through a trusted per-run relay.

Build the infrastructure image, pull the reviewed official task images, and provision dedicated service snapshots for service-backed tasks. Use `--service-host` for fixed service relays, a fresh `--output-dir`, and `--tool-protocol json` only for endpoints lacking native tool calling. On hosts requiring same-bridge forwarding support, `--manage-bridge-forwarding` adds/removes a run-scoped rule using passwordless sudo. It does not change the global policy.

The retired arbitrary-container tools and same-container grading builders remain blocked. Installation tasks retain container-local root with bounded capabilities; no task uses host networking. See [runtime commands](docs/TAC_RUNTIME.md) and [security boundaries](docs/TAC_SECURITY.md). Archived data and offline statistics are unchanged.
