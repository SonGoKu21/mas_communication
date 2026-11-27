# TAC Security Containment Implementation Plan

> Execute inline with test-driven-development; independent whole-branch security review after implementation.

**Goal:** Remove reachable insecure TAC live execution and reject invalid evaluation outcomes.
**Architecture:** Keep pure evidence functions; remove legacy side-effecting live bodies; fail with one shared security exception. Keep a pure strict score validator requiring explicit process and retrieval status.
**Tech Stack:** Python standard library, unittest/pytest, GitHub Actions.
**Spec:** docs/superpowers/specs/2026-11-27-tac-security-design.md

## Global Constraints
- No network host/root task fallback or opt-out.
- No historical dataset/result changes.
- No unverified replacement live-sandbox claim.

## Review Focus
- Both CLI modules must work without AutoGen installed and stop before side effects.
- Direct callable tools/legacy command builders cannot bypass suspension.
- Forged full-score JSON with failed/missing evaluator status never passes.
- Python booleans and non-finite values cannot masquerade as numeric scores.
- Other benchmark modules and pure archived-evidence transforms retain existing behavior.

## Tasks
1. Baseline existing TAC evidence tests. Write failing regression tests for side-effect-free CLI suspension, direct runner/tools/builders, and strict score cases. Run them and record expected failures.
2. Add shared security exception/guard and score parser; remove insecure live paths; preserve evidence transform APIs. Run new tests and TAC contract tests.
3. Document live TAC suspension prominently in README/config/reproduction guide; add focused offline CI. Run full code tests and relevant export/analysis checks; record environment-related failures explicitly.
4. Independent review, resolve important findings with tests, commit and push the authorized fix to GitHub without overwriting remote updates. Verify remote SHA and CI.
