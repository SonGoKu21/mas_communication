# TAC isolated runtime implementation plan

**Goal:** Restore working online TAC baseline and communication experiments after real isolation and grading validation.
**Spec:** docs/superpowers/specs/2026-11-28-tac-isolated-runtime-design.md
**Execution:** Inline, test-first; independent security review before restoring/publishing live entry points.

## Constraints

- Preserve the 15 official artifact-task graders and frozen historical outputs.
- Never run an agent-modified interpreter or executable in the trusted grading container.
- Use separate trusted initialization/grading and untrusted task/probe containers.
- Network is default-deny; only configured benchmark services and public download proxy are reachable.
- Official image IDs, grader hashes, results and run identity are bound by the trusted controller.
- No unsafe legacy fallback. Unsupported profiles fail before model/container work.

## Tasks

1. Audit pinned upstream source and actual image initialization/NPC/data contents. Add tests for validated profiles, safe artifact archives, protocol/result binding and strict grading errors. Implement small pure contracts.
2. Implement network gateway and namespace policy helper with tests for public-address/domain enforcement, service allowlists and IPv6 denial. Build its image and verify real Docker traffic boundaries.
3. Implement clean grading worker and controller: trusted pre-agent image, workspace-only artifact transfer, narrow isolated command probes, inaccessible result channel, exit/error checks and cleanup. Test attempted grader/dependency/result tampering with real containers.
4. Restore model agents and baseline/communication CLIs through the new runtime. Preserve trace and summary fields. Check initialization/NPC credential handling and service compatibility.
5. Validate official installation and workspace/service graders, plus an online experiment smoke run; run full offline tests and independent review. Update security/reproduction docs and manifest, push branch, verify CI, then publish verified supported entry points.

## Review focus

Host/metadata access, gateway escape and DNS rebinding; init/NPC credential persistence; malicious artifact links/files; untrusted command execution leaking into grading; forged/stale/missing scores; environment error versus task failure; cleanup after partial initialization; service and package-install compatibility.
