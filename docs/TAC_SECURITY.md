# TheAgentCompany security status

Updated: 2026-11-27

## Immediate containment

The legacy live TAC baseline and communication runners are suspended. Their executable host-network launch and same-container grading paths have been removed. CLI entry points stop before creating output directories, loading benchmark assets, contacting a model or invoking Docker. The callable runner, TAC model/coordinator/operator entry points, shell tools and initialization/evaluation command builders also reject invocation. There is no flag or environment variable to restore the removed path.

The affected earlier implementation used host networking, ran agent shell actions and the grader in the same task container, copied scoring JSON from that container and recorded evaluator exit status without using it to gate score acceptance. These are trust-boundary problems. This update does not establish whether any archived execution was attacked or whether any historical scientific conclusion changes. The report's specific tamper paths and deployment-dependent service exposure require independent reproduction.

Archived evidence, pure task-evidence transforms, published data, statistics and the static evidence explorer remain available. Historical results have not been rewritten. Other benchmark adapters are outside the scope of this TAC containment and are not certified secure by it.

## Score validation

The pure `task_success_from_evaluation` helper requires explicit integer-zero evaluator and result-retrieval exit codes, a dictionary result, a dictionary `final_score`, finite numeric `result` and `total`, positive total, nonnegative result and full credit. Missing codes, booleans, strings, missing totals, partial scores and non-finite values fail closed.

Score-schema validation does not prove grader trust or result provenance. The helper cannot enable a suspended live runtime, and an agent-produced JSON file must not be treated as a trusted grade merely because its schema is valid.

## Requirements for a replacement runtime

Before re-enabling live TAC, a replacement must demonstrate all of the following:

- Agent networking is isolated from host loopback, infrastructure/management services and cloud metadata. A bridge alone is insufficient without explicit destination and egress policy. Required benchmark services use a controlled topology.
- Task agents use appropriate least privilege. Root-dependent installation tasks require a separately reviewed execution design; switching the UID without validating task semantics is not sufficient.
- Grading code, interpreter, imported dependencies, configuration and control channel remain outside agent modification. A read-only grader script in an otherwise agent-controlled runtime is insufficient.
- The trusted controller binds a fresh result to the correct run/task and accepts it only after successful grading and retrieval. Stale, pre-created, malformed or agent-authored result files cannot be accepted as trusted output.
- Docker-based tests demonstrate blocked host/metadata access, blocked grader/dependency tampering and rejection of the reported score-flip paths, along with representative clean-task compatibility.

No replacement live TAC sandbox or Docker end-to-end validation is claimed in this containment release.

## Verify containment offline

From `code/`, using Python 3.11 or newer:

```sh
PYTHONPATH=src:. python3 -S -m unittest discover -s tests -p 'test_theagentcompany_*.py' -v
```

This requires neither AutoGen nor model credentials, Docker or benchmark assets. The tests cover CLI and direct-call refusal, no output creation, no container/model execution through the suspended entry points, failed evaluator/result-copy status and malformed/partial/non-finite scoring data. The normal full code test suite still requires its documented dependencies.
