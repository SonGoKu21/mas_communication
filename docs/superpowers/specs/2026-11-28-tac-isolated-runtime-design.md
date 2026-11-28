# Isolated TAC live runtime

## Outcome and scope

Restore the baseline and communication experiment CLIs with a verified execution path for the 15 TAC tasks used by this artifact. Preserve official task instructions, grader code and checkpoint semantics. Run installation tasks with container-local root where necessary, without giving task code host networking, Docker access, model credentials or access to trusted grading processes. Historical data is unchanged. Unsupported task profiles fail clearly instead of silently using the retired runner.

## Architecture

Use four separate domains per run: trusted initialization/NPC container, untrusted task-agent container, trusted grading container, and untrusted command-probe containers. Resolve and pin the original official task image ID once. Initialize in the trusted container, then clone its prepared filesystem into the task-agent container. NPCs stay in the initialization container. The grader starts from the prepared **pre-agent** image, never from agent-modified Python, `/utils` or system libraries. It receives only a validated `/workspace` artifact snapshot and the host-owned trajectory. Each run has fresh container names, internal network and result nonce.

The official graders for the 15 artifact tasks read workspace files and/or benchmark services. Only the Go/OpenJDK installation graders require command execution. A trusted grading bootstrap redirects those exact approved probes (`go version`, `java --version`, including executable discovery) across an inherited stdin/stdout protocol to the controller. The controller executes them in separate network-less, read-only containers made from the **post-agent** task snapshot. Thus agent binaries can never run in the grader's process/filesystem/network domain. The official evaluator's trusted score serialization executes only inside the clean grading container. No result file from the task agent is read as a grade.

Grade subprocess frames and the final result use a private per-run nonce on Docker-attached pipes. The controller accepts exactly one final result, bound to run/task/image, after evaluator exit 0 and successful schema/checkpoint validation. Every invalid frame, unexpected command, timeout, malformed result, failed grader or missing result is an evaluation error rather than a task success. The score parser alone never establishes trust.

## Network and privileges

Task agents attach only to a fresh Docker `--internal` bridge. They have no host mounts, published ports, host PID namespace or Docker sockets. Use `--cap-drop ALL`, `no-new-privileges`, PID/memory/CPU limits; add only container-local file-ownership/UID capabilities needed by root package installation. The controller starts every agent command itself; user-provided paths and task names are never interpolated into host shell commands.

A trusted gateway stays on the internal bridge. Host-owned fixed relays bind only that bridge's gateway address on random ports and forward administrator-configured TAC service endpoints; public DNS/downloads are handled on the trusted controller. This topology also works when ordinary Docker bridge DNS is unavailable, without changing daemon configuration. An authenticated fixed-path relay permits trusted initialization/NPC/grading calls to a localhost model while keeping the provider key on the host. Agent traffic is restricted further by network-namespace rules installed from a short-lived trusted helper with NET_ADMIN; the agent itself never receives NET_ADMIN. Model/control/init-only ports are excluded from the agent's allowlist. Public downloads use a separate HTTP CONNECT proxy with exact configured hostnames, public-address resolution checks, connection pinning and no access to private, loopback, link-local or metadata addresses. There is no unrestricted bridge/host-network fallback. IPv6 is denied consistently. Per-run gateway/container cleanup touches only this run's resources.

## Compatibility and validation

Review the pinned official evaluators, task Dockerfiles and initialization scripts. Audit all 15 profiles for file access, code execution and service needs. Preserve official grade logic; any deliberate shim is narrow and documented. Reject unsafe workspace tar paths, devices and escaping links before passing artifacts to grading. Pin the initialization/grading bootstrap and image provenance outside agent control. Do not place LLM keys in the task container's environment, filesystem or trajectory.

Validation must include unit/contract tests, real Docker tests for host loopback and metadata denial, service allowlists, root install actions, grader/stdlib replacement, forged result files, failing evaluator, wrong-run/stale result rejection, cleanup, and official Go/OpenJDK grading before/after actual installation. Add at least one workspace-based official grader and an online experiment smoke run. Run the full existing offline suite and retain evidence with image IDs. Re-enable supported online CLIs only after these checks pass. Do not claim universal safety, unchanged outcomes for all stochastic runs, or compatibility for untested upstream tasks.

## Alternatives considered

Non-root-only execution breaks the installation tasks. Making only `/utils/eval.py` read-only leaves Python libraries and process/result paths mutable. Running a grader in the agent's committed image imports hostile dependencies. The selected design keeps official grading in a clean separate image and confines task-state command execution to untrusted probe containers.
