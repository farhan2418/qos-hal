# T1: fidelity of the reconstructed Target

Compares eight ways of transpiling the same circuits (see `run_fidelity.py`
for the full rationale):

| Arm | Target |
|---|---|
| `native` | the provider's own Target (ground truth) |
| `reconstructed` | built by qos-hal from the daemon's data (the system under test) |
| `reconstructed_local` | same extraction and build code, run on the harness's own provider backend object. Same data snapshot as `native`, so native vs this arm isolates representation loss |
| `oracle_durations` | `reconstructed_local` plus native durations and dt |
| `oracle_control_flow` | `reconstructed_local` plus the native-only control-flow operations |
| `oracle_full` | durations plus every native-only operation. Should reproduce native |
| `topology_only` | as `reconstructed` with every error removed (ablation) |
| `native_reseed` | native again with a different transpiler seed (noise floor) |

The oracle arms are harness-only: they measure what adding each missing piece
to the reconstruction would buy.

**Since commit "carry durations and control flow", the reconstruction itself
includes durations, dt and control-flow operations.** That makes
`oracle_durations` and `oracle_control_flow` identical to `reconstructed_local`
by construction, and leaves `oracle_full` as the one informative oracle: it adds
only the vendor-specific operations the HAL deliberately does not carry
(`xslow`, `measure_2`, ...). If `reconstructed` equals `native` and `oracle_full`
adds nothing, those operations do not matter. Results from before that commit
are the "before" half of a before/after comparison; pin the same `--backend`
for both runs.
`meta.json` also carries a `target_discrepancy` report that compares the error
values of the three Targets directly (no transpile needed).

Every arm's output is scored against the **native** Target: log-ESP,
two-qubit gate count, depth, and whether each operation is accepted by the
native Target (ISA validity).

## Dry run (no IBM access)

Runs the real daemon stack against a simulated heavy-hex device. This
validates the harness only; the numbers say nothing about real hardware.

    cd HAL
    pip install -e ".[dev,experiments]"
    python -m experiments.run_fidelity --mode simulated --quick

## Real run

Terminal 1, daemon with calibration caching disabled so the daemon and the
provider read calibration from the same moment:

    export QOS_IBM_TOKEN=...  QOS_IBM_INSTANCE=...
    export QOS_CALIBRATION_TTL_SECONDS=0
    python -m qos_hal.daemon

Terminal 2 (same environment variables, because the harness itself fetches
the native Target from the provider):

    python -m experiments.run_fidelity --mode ibm --quick          # smoke test first
    python -m experiments.run_fidelity --mode ibm --workers 4      # full run

Transpile-only: no jobs are submitted and no queue time is used. Check
`meta.json` after the run: `client_get_target_matches` and
`local_timestamp_matches_native` should be `true`. `calibration_timestamps_match`
compares the daemon with native; if it is `false`, read `target_discrepancy`
in `meta.json` to see how many error values actually differ.

Outputs go to `experiments/results/<time>_<backend>/`: `results.csv` (one row
per case and arm), `summary.csv`, `meta.json`, and two figures.

Full run size: 12 circuits x 2 optimization levels x 20 seeds x 8 arms. Use
`--workers` to parallelize, `--families` / `--max-qubits` / `--seeds` to
shrink it.
