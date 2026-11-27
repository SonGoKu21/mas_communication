# TAC live execution containment

The public artifact must no longer launch a root-capable task agent on the host network or trust a grader running in that same mutable container. The disclosed legacy TAC live runner is suspended, without an environment-variable or command-line opt-out. Offline evidence parsing, analysis and browsing remain available. Historical results and data are not rewritten.

## Approaches
Changing only the network and user flags leaves the grading trust boundary unresolved and breaks installation tasks that require root. A new trusted grader and isolated service topology needs benchmark image validation and Docker integration tests unavailable in this environment. The chosen immediate containment is to remove executable legacy container/evaluation paths, fail clearly before any Docker/model/output side effect, and centralize strict score validation. This is a containment release, not a claim that a replacement live TAC sandbox has been verified.

## Required behavior
Both TAC CLI entry points and the callable run_instance stop with a clear security error before reading external assets, creating output directories, contacting models or launching containers. TAC shell tools and legacy initialization/evaluation command builders also reject invocation. No hidden override reopens these paths. Pure task-evidence transforms remain usable. A score can pass only with explicit evaluator exit code 0, successful output retrieval, a dictionary final_score with finite nonnegative numeric result and finite positive total, and full credit. Booleans, strings, NaN, infinity, missing totals and partial credit fail. No parser alone is evidence of a trusted grader.

## Re-enabling live TAC
A later implementation must isolate the agent from host loopback, cloud metadata and management endpoints; use least privilege appropriate for each task; run grading and its dependencies outside agent write/control; establish fresh trusted result provenance; reject evaluator errors; and pass Docker-based network, grader-tamper and score-flip regression tests. No blanket safety claim is made for other benchmark adapters.
