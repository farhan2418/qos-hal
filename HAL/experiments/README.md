# T1: fidelity of the reconstructed Target

Compares four ways of transpiling the same circuits (see `run_fidelity.py`
for the full rationale):

| Arm | Target |
|---|---|
| `native` | the provider's own Target (ground truth) |
| `reconstructed` | built by qos-hal from the daemon's JSON (the system under test) |
| `topology_only` | as above with every error removed (ablation) |
| `native_reseed` | native again with a different transpiler seed (noise floor) |

Every arm's output is scored against the **native** Target: log-ESP,
two-qubit gate count, depth, and whether each operation is accepted by the
native Target (ISA validity).

## Dry run (no IBM access)

Runs the real daemon stack against a simulated 65-qubit device. This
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
`meta.json` after the run: `calibration_timestamps_match` and
`client_get_target_matches` should both be `true`.

Outputs go to `experiments/results/<time>_<backend>/`: `results.csv` (one row
per case and arm), `summary.csv`, `meta.json`, and two figures.

Full run size: 12 circuits x 2 optimization levels x 20 seeds x 4 arms. Use
`--workers` to parallelize, `--families` / `--max-qubits` / `--seeds` to
shrink it.
