# Release validation

Validated on 2026-09-29 in an independent publication checkout. No live model or benchmark experiment was run.

| Check | Result |
|---|---|
| Shared experiment code | 1,397 tests passed; 85 subtests passed |
| Historical protection runtime | 20 tests passed; 48 subtests passed |
| Targeted evidence checks | 45 tests passed; 53 subtests passed |
| Recovery boundary | 38 tests passed; 44 subtests passed |
| Reddit recovery | 20 tests passed |
| Position inference policy | 5 tests passed |
| Position Admin semantics | 21 tests passed; 6 subtests passed; 3 optional original-archive checks skipped |
| Position Qwen runtime | 9 tests passed |
| Paired-analysis unit checks | 14 tests passed |
| Static export unit checks | 10 tests passed |
| Website catalog | 26,613 unique indexed records; 6,800 detailed exports; case and task references valid |
| Browser checks | Home, methodology, paper cases, replay, comparison, downloads, stable numbering, error recovery and mobile layout passed |
| Privacy paths | No flagged personal home paths, numbered storage mounts or non-example machine IPs in tracked text |

Offline analyses reproduced the 1,408-unit common fault cohort, independently recounted 1,296 model/topology contrasts and 324 failure-overlap groups, reproduced 135 matched position cells including the Admin table, and reconciled silent failures and protection resource accounting. Figure 7 is distributed as manuscript-reported plot values and is not included in the claim of per-execution recomputation.

Figures 2–11 were extracted from the bound manuscript digest and visually checked. Source links in the methodology resolve to files in this release. A separate code review checked portability, dependency closure and evidence references.

Full live reproduction requires external benchmark assets and configured services. Historical gate fixtures are offline test data, not current service admission. The original local experiment sources and previous staging checkout were not edited by release curation.

## Manuscript content synchronization — 2026-10-01

Updated the title, findings, taxonomy citations, statistical protocol and Figures 1–11 against the latest manuscript digest recorded in `web/site/data/paper-alignment.json`. The source-mapping percentage uses 3,600 faulted executions, separate from 180 clean controls. The manuscript PDF is not distributed.

Fresh checks: 10 static-export tests; catalog uniqueness, case links and task mapping; anonymous archive loader; all 6,832 archive scripts byte-verified against JSON; home, methodology and paper-case browser checks including mobile layout; private-path audit with zero findings. All passed. Figure crops were visually inspected. Experiment implementations and archived execution records were unchanged; no new experiment results are claimed.

## TAC security containment — 2026-11-27

The legacy TAC live runtime is suspended and its host-network task launch and same-container grading bodies have been removed. Pure archived-evidence transforms and all published historical data remain unchanged. See `docs/TAC_SECURITY.md` for the compatibility impact and requirements for a replacement.

Fresh local checks on the containment change:

- Original shared-code baseline: 1,397 tests and 85 subtests passed.
- Revised shared-code suite: 1,406 tests and 122 subtests passed.
- TAC containment/evidence suite under Python with site initialization disabled (`-S`): 16 tests passed, without AutoGen, Docker, model credentials or benchmark assets.
- Static export unit tests: 10 passed.
- Website verification: counts, unique IDs, trace/finding references, privacy patterns and fixed task mapping passed.
- Independent read-only security review: no blocking findings; strengthened the CLI tests to propagate `-S` into child interpreters.

No live model request, task container, exploit reproduction or experiment-server deployment was performed. The changes establish containment of the removed runtime, not a verified replacement sandbox or evidence that historical runs were or were not attacked. Other benchmark adapters are outside this security review.

## TAC isolated online runtime — 2026-11-28

This update replaces the containment-only live entry points with a separate task/grading runtime. Historical artifacts, figures, website data and analyses remain unchanged.

Fresh checks on the restored runtime:

- Full shared-code suite: **1,427 tests and 176 subtests passed** in 182.56 seconds in a dedicated server environment.
- SDK-free boundary tests: **21 passed**; TAC evidence/legacy-bypass tests: **16 passed**, including unsupported-task CLI refusal before side effects.
- Website export tests: **10 passed**; catalog, fixed task mapping, references and source privacy checks passed.
- **Five real Docker regression tests passed** in 273.125 seconds, including idempotent cleanup. Official-image regressions cover Go/JDK installation from 0/2 to 2/2; fake result and task-stdlib modification; evaluator exit failure; host loopback, host model, metadata and control-port denial; trusted model relay; workspace transfer/deletion and malicious-link rejection; and allowed-service versus unrelated-port access.
- Independent local review found a chained-link transfer issue and two correctness issues (usage aggregation and failed-removal tracking). All were fixed; transfer/cleanup regression tests demonstrate the original failures and corrected behavior.

Online acceptance uses the existing local Qwen/Qwen3-8B service without restarting it. The restored communication CLI completed the clean OpenJDK task with official full credit and recorded 18 model calls (17 Coordinator/Operator calls plus one Verifier call). Both scheduled communication runs received official full credit. The clean condition succeeded; omission of the evaluation message produced the expected downstream communication failure, with zero invalid runs. The restored baseline CLI independently completed Go with 2/2. Tool calls use the explicit JSON transport because that server has native tool calling disabled. Earlier model-selected Go package errors are valid task failures and were not converted into success.

The server has a restrictive existing FORWARD policy. Validation uses the opt-in, exact per-run bridge/subnet rule; no global policy, Docker daemon setting or existing experiment container was changed. Official task images are separate from the trusted network image. The infrastructure build used a cached Python 3.11 base; task images use their own original runtime. Shared tests used the dedicated server Python 3.10 environment; CI also checks SDK-free contracts on Python 3.11 and 3.12.

The 15 profiles are source-reviewed against a pinned upstream commit and checked against actual evaluator hashes at startup. Five available official images were audited successfully. Installation, workspace and relay tests do not constitute full end-to-end validation of every service/NPC task: the workspace relay fixture skips ownCloud reset, and service-backed experiments require dedicated official services/snapshots. These results establish working representative experiments and the tested grading/isolation boundaries; they do not determine whether past runs were attacked or certify other benchmark adapters.

Online acceptance preceded the last cleanup-only refinement. Its original audit warnings are retained in the acceptance record; exact scoped rules, containers, images and networks were checked absent. The five Docker tests and full suite used the runtime source hashes in that record.

See [runtime commands](docs/TAC_RUNTIME.md), [security boundaries](docs/TAC_SECURITY.md), and the sanitized machine-readable acceptance record in `docs/validation/tac-20261128.json`.

### Direct TCP assertion follow-up

Three affected Docker tests were rerun with stronger network assertions: **3 passed in 150.609 seconds**. These require TCP connection failure to actually listening host/gateway relays; HTTP 401/404/501 responses cannot count as isolation. Positive download, trusted-model and allowed-service controls still pass. Runtime implementation is unchanged from commit `7700816`. Resource cleanup checks passed. The updated test-file hash and the unchanged runtime hashes are in [the TCP acceptance supplement](docs/validation/tac-tcp-20261128.json).
