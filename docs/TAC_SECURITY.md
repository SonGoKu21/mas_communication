# TheAgentCompany isolated runtime

Updated: 2026-11-28

The live baseline and communication entry points use `mas_faults.tac`. The former host-network launch, arbitrary container-name tools and same-container evaluation builders remain blocked; no flag restores them. Archived results are unchanged.

## Execution and grading boundary

Each run creates an internal Docker bridge and a gateway. Agent containers have no host networking, host mounts, Docker socket, published ports or shared PID namespace. They drop all capabilities except CHOWN, DAC_OVERRIDE, FOWNER, SETUID and SETGID, retain no-new-privileges, and have CPU, memory and PID limits. Container-local root is necessary for the official Go/JDK installation tasks. This requires a patched Linux Docker host; containers share its kernel and are not virtual machines.

A trusted initializer runs official initialization before the agent starts. NPCs stay in that separate initializer. The controller snapshots the prepared filesystem once; the agent and independent grader start from that snapshot. Empty read-only mounts hide `/utils` and `/npc` from the agent.

The grader uses the clean interpreter, libraries, reference data and evaluator, never the agent's modified runtime. Its decrypted evaluator SHA-256 must match a reviewed task profile, checked before agent startup and again at grading. Only a bounded, validated `/workspace` archive and a controller-owned trajectory enter the grader. Absolute paths, traversal, devices, FIFOs, hard links, duplicate paths, extraction through symlinks, and symlink targets containing parent traversal are rejected. These restrictions can reject unusual repository links; rejection is an evaluation error.

The reviewed Go/Java evaluators need task-installed executables. Only their exact version/discovery requests are delegated to separate post-agent snapshot containers with no network, read-only root filesystem, no capabilities and resource limits. Those executables never run in the trusted grader. Probes use the same login-shell environment as task commands, so persistent PATH installations work.

Results travel through the controller's private attached stdin/stdout protocol, bound to a nonce, run, task and prepared image. A grade requires one valid result, successful evaluator exit, valid checkpoints, finite scores and consistent totals. Agent-created result files are ignored. Missing, stale, malformed or failed evaluations become invalid runs with unknown outcomes; they are excluded from task-success denominators.

## Network and credentials

A trusted helper configures default-deny IPv4/IPv6 rules before task execution; the agent never receives NET_ADMIN or NET_RAW. Only the gateway's declared benchmark service ports and download proxy are available to the agent. Initialization/reset, Redis and model relay ports are restricted to trusted components. Host loopback, host model ports, cloud metadata and arbitrary private destinations are inaccessible.

Host-owned relays bind only the new bridge's private gateway address on ephemeral ports. They forward fixed administrator-configured benchmark endpoints. The download proxy accepts only configured exact domains on HTTP/HTTPS, rejects private or mixed DNS answers and pins the resolved public IP. Redirect destinations must independently pass this policy. A local model remains usable without exposing its host port: the trusted model relay accepts a per-run token and a fixed completion path; the provider key stays on the controller. A pre-agent filesystem scan rejects persistence of the relay token in visible task files.

Normal Docker hosts need no host firewall changes. On hosts whose existing FORWARD policy blocks same-bridge traffic, `--manage-bridge-forwarding` uses passwordless sudo to add and remove one exact rule limited to that run's bridge, subnet and unique comment. It never changes the global policy. Use it only when required by the host.

## Supported profiles and prerequisites

`code/src/mas_faults/tac/profiles.json` records the 15 task evaluators used by this artifact, reviewed against upstream commit `98b68ef82a47690c316f42fddb05baafaab56851`. Other tasks fail before model, Docker or output access. Official image tags are resolved to immutable local image IDs for each session and audited. Unknown evaluator versions fail closed.

Service-backed tasks require their corresponding official services and snapshots to be provisioned by the operator. Initialization performs official service resets: use a dedicated benchmark service deployment and serialize tasks sharing that deployment. Do not point resets at unrelated or production services. Profiles establish reviewed grading behavior; they do not constitute full end-to-end validation of every service/NPC task.

Real Docker validation covers official Go and JDK installation (0/2 to 2/2), agent dependency/result tampering, evaluator failure, host/metadata/control-port denial, public downloads, an official workspace grader including deletion and malicious-link rejection, a disposable service relay fixture, and a trusted local-model relay. The workspace fixture deliberately skips full ownCloud initialization. Online local-Qwen baseline and multi-agent outcomes are reported separately in `VALIDATION.md`; a model's task failure remains a task failure.

Cleanup targets only recorded resources from the current run. Docker failures are recorded in `tac-isolation-audit.json`; failed removals stay tracked for a final retry. Forced termination or host failure may require administrator cleanup of resources labelled `mas.tac.run`; never globally prune a shared experiment host.

See [reproduction commands](TAC_RUNTIME.md).
