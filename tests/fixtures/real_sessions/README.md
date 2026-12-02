# Real-session compatibility fixtures

These compressed JSON files contain recording inventories captured from the
production preprocessing worker on December 2, 2026. They preserve its metadata
observations, including source assets, probe geometry, sample counts, recording
segments and analyzer membership. They contain no signals, spike trains,
credentials or executable pickles. Together they occupy less than 1 MB.

| Mouse | Discovery computation | Workflows retained |
| --- | --- | --- |
| 860083 | `b8bae44d-0cce-4a07-9aa0-08d8f1b6ff1c` | Three dates; twelve quadbase collections per date; main plus two presumed surface blocks; optogenetic sorting |
| 854005 | `be048d5d-93d9-4dc6-adac-c0b010e8df52` | Two dates mixing four-shank streams and split quadbase streams, with different block membership |
| 856493 | `d519fe8f-040f-4fce-b4c8-4146026943f3` | Mixed streams on July 22; main-only ProbeC streams on July 23; the manifest's ProbeA request must fail |
| 795380 | `ddc7369e-310d-4850-9ede-4e113b820222` | Four-shank streams with eight presumed surface blocks; ProbeB is absent from the June 30 sorting |

The files come from `ephys_inventory.json` in
[the production worker](https://codeocean.allenneuraldynamics.org/capsule/3646731/tree).
Only JSON serialization and gzip compression changed; metadata values were not
rewritten. The inventories describe what discovery observed, rather than the
roles or selections a new planner should choose.

`test_real_session_contracts.py` defines the supported collection membership,
physical shanks, main experiment and surface-block counts explicitly. Its 62
positive cases cover all observed sorted collections, including one collection
outside the original manifests. Additional cases preserve input observations
and reject the real ProbeA/ProbeC mismatch. Run them without credentials or
network access:

```bash
uv run pytest tests/test_real_session_contracts.py
```

Treat changed expectations as compatibility decisions requiring review. Do not
regenerate them from planner output. To add a session, capture its worker's
inventory, record its computation here, and document the expected behavior from
the acquisition workflow and reported failure. Preserve metadata even where it
exposes missing sorting or heterogeneous stream membership.

These tests begin at the inventory boundary; they cannot catch a bug that
created the inventory itself. The adjacent `inventory_858398` and
`inventory_762286` fixtures retain source metadata for inventory construction,
heterogeneous NP2 geometry and NP1 AP/LFP multisegment regressions.
`inventory_860083_unsplit` protects the three-segment analyzer mapping.
Extraction tests separately check output contracts using synthetic traces and
analyzers. These fixtures do not replace real-signal excerpts, GUI validation,
or a production trigger-to-pack check before deployment.
