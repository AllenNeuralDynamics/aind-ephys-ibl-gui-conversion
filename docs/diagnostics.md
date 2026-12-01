# Validation preserves failed expectations and their evidence

The converter owns recording and sorting compatibility checks. Preprocessing
owns manifest and histology checks. Capsules own execution and transport
failures. Each layer explains its own expectations; the trigger displays those
explanations without implementing recording rules.

## Diagnostic contract

`aind_diagnostics.Diagnostic` represents one unmet expectation. Its stable code
identifies the check; its ID identifies that check's subject and evidence.
The message explains the problem, `expected` states the requirement, and
`observed` retains structured values. `subject` identifies the affected
recording, collection, asset, manifest row and column when known. `evidence`
references source metadata by asset and relative path. `next_step` gives a
supported action without claiming a correction has been established.

Each diagnosis distinguishes these outcomes:

| Outcome | Meaning |
| --- | --- |
| `failed` | The check ran and its expectation was not met. |
| `unknown` | The check could not establish the necessary facts. |
| `unsupported` | The reader does not support the observed configuration. |
| `blocked` | Another failed check prevented this check from completing. |

Severity is independent of outcome. Missing sorting coverage can be a warning
while an unreadable required source blocks execution. A diagnostic does not
change conversion policy: existing findings still determine plan readiness.

An unavailable source is not evidence of an empty recording. An unsupported
preprocessing operation is not evidence that the manifest is incorrect.
For example, when a manifest asks for ProbeA streams and the inspected output
contains ProbeC streams, report both observations and ask the author to verify
the correspondence. Do not automatically rename the streams or their tracks.

`DiagnosticReport` carries diagnoses and independent progress `facts` under
wire version `1.0.0`. Report facts can include manifest coverage even if a later
conversion check fails. Facts do not imply overall success.

## Prerequisites and rendering

`caused_by` contains diagnostic IDs. A blocked segment mapping can refer to
the unsupported source description that prevented it, and sorting selection
can refer to the blocked mapping. `PLAN_PREREQUISITES` declares these
dependencies for conversion checks. A missing cause or cycle is rejected.

The human-readable report shows root causes and groups equivalent causes
across subjects. Twelve streams with the same unsupported wrapper produce one
explanation and twelve affected locations. The complete report retains all
diagnoses, evidence and dependency links. Its bounded summary can abbreviate
large sets of locations; abbreviating the summary never removes evidence.

Diagnostic IDs remain stable across serialization. URL query credentials are
redacted before IDs are assigned. Input inspection retains exception types
and safe service error codes such as `AccessDenied`, without copying service
responses, request headers or credential-bearing exception strings.

## Adding a check

Add the check where its evidence is available. Supply concrete observations
and references there, before returning a boolean or raising an exception.
For conversion-plan checks, emit the existing finding through `_issue` and
register its message, expectation and next step in `PLAN_CHECKS`. Add failed
prerequisites to `PLAN_PREREQUISITES` when appropriate. The catalog coverage
test fails if a planner finding lacks its diagnostic contract.

Keep the check and explanation in the owning library. In preprocessing, return
a `CheckResult` carrying diagnoses from viability checks and preserve them
in coverage rows. The private legacy tuple-unpacking form remains available.
Use `DiagnosticError` to carry a report through exception boundaries when
the converter must refuse execution.

Tests should establish the observed values and authorable location, distinguish
absence from inability to inspect, verify prerequisite links, and check that
the rendered explanation names the problem and a justified action. Include a
transport regression when adding a new kind of evidence. Checking only the
exception type or taking a text snapshot does not verify these properties.

## Capsule transport and compatibility

Plans retain their existing findings and add `diagnostic_version` and
`diagnostics`. Coverage rows add optional `diagnostics`. Older artifacts without
these fields retain their legacy error path. Diagnostic wire versions are
independent of plan and inventory versions.

The worker saves a bounded summary and progress facts in its existing
`diagnostics/<stage>/<scope>/failure.json`, plus a full `report.json` in that
same namespace. The plain full traceback remains in `traceback.txt`.
Discovery collects saved plan diagnoses and coverage before returning failure.
Other stages do not require discovery artifacts to report an exception.

The trigger validates the wire version, common fields and causal graph. It
accepts unknown domain codes because the producing library supplies the
explanation. It reads full reports with a 2 MiB limit, keeps the bounded summary
and facts if detailed evidence is unavailable, and can read coverage directly
from failed legacy computations. Signed download URLs are never persisted.

The portable Pydantic models, graph validation and text rendering live in
[aind-diagnostics](https://github.com/AllenNeuralDynamics/aind-diagnostics).
The converter retains its `diagnostics` import path as a compatibility re-export.
Local failure artifacts and exception presentation live in
`aind-code-ocean-pipeline-utils[diagnostics]`; bounded remote retrieval and
structured outcome propagation live in `aind-codeocean-dispatch[diagnostics]`.
These Code Ocean packages are not dependencies of the scientific libraries.
The capsules contain only runtime wiring and domain-specific summary adapters. Unexpected exceptions retain their original cause chain
and traceback, with an execution diagnostic asking for investigation rather
than attributing the failure to the data. Failure reporting must never mask
the original exception when an artifact is malformed or cannot be written.
