"""
T1: fidelity of the reconstructed Target.

Eight arms transpile the same circuits:
  native              the provider's own Target (ground truth)
  reconstructed       Target built by qos_hal from the daemon's data
                      (the system under test)
  reconstructed_local the same extraction + build_target code run on the
                      harness's own provider backend object, bypassing
                      the daemon. Same data snapshot as native, so
                      native vs this arm isolates representation loss
  oracle_durations    reconstructed_local plus the native Target's
                      durations and dt
  oracle_control_flow reconstructed_local plus the native-only global
                      operations (control flow such as if_else), no
                      durations
  oracle_full         durations plus every native-only operation: all the
                      information the HAL does not carry. Should
                      reproduce native; if it does not, something else is
                      missing.
                      (The oracle arms are harness-only. They measure what
                      adding each piece to the reconstruction would buy.)
  topology_only       as reconstructed, every error value removed
                      (ablation: what does calibration buy?)
  native_reseed       the native Target with a different transpiler seed
                      (noise floor)
Comparing reconstructed with reconstructed_local isolates the effect of
the daemon path (a different data snapshot, caching, serialization).

Every arm's output is scored against the NATIVE Target, so no arm is
graded by its own error model. See experiments/README.md for how to run.

Only this harness touches the provider SDK (to fetch the native Target
in --mode ibm). The client path under test never does.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import qiskit
from qiskit import transpile

from experiments.circuits import BenchmarkCircuit, build_suite
from experiments.metrics import circuits_identical, compute_metrics, same_circuit_up_to_phase
from experiments.target_tools import (
    add_native_only_operations,
    add_native_timing,
    duration_coverage,
    target_discrepancy,
)
from qos_hal.backend import CalibrationData
from qos_hal.client import QosHalClient
from qos_hal.target_builder import build_target

ARMS = (
    "native", "reconstructed", "reconstructed_local",
    "oracle_durations", "oracle_control_flow", "oracle_full",
    "topology_only", "native_reseed",
)
COMPARED_ARMS = ARMS[1:]
NOISE_FLOOR_SEED_OFFSET = 100_000  # native_reseed uses seed + this
ROW_FIELDS = [
    "family", "n_qubits", "circuit_id", "opt_level", "seed", "arm",
    "depth", "two_qubit_gates", "total_ops", "log_esp", "esp",
    "ops_without_error_data", "isa_valid", "isa_invalid_ops",
    "identical_to_native", "same_up_to_phase", "transpile_seconds", "error",
]

_CTX: dict = {}


# ---- Target preparation --------------------------------------------------

def strip_calibration(cal: CalibrationData) -> CalibrationData:
    """Same device, no quality information: every error and coherence
    value becomes 'unknown' (NaN), which build_target turns into None."""
    nan = float("nan")
    return CalibrationData(
        backend_name=cal.backend_name,
        timestamp=cal.timestamp,
        gate_errors={k: nan for k in cal.gate_errors},
        readout_errors={q: nan for q in cal.readout_errors},
        t1_seconds={q: nan for q in cal.t1_seconds},
        t2_seconds={q: nan for q in cal.t2_seconds},
        gate_durations=cal.gate_durations,  # the ablation removes quality data only
    )


def targets_equivalent(a, b) -> bool:
    """Same operations, same per-qubit support, same error values."""
    if set(a.operation_names) != set(b.operation_names):
        return False
    for name in a.operation_names:
        pa, pb = a[name], b[name]
        if set(pa) != set(pb):
            return False
        for qargs in pa:
            ea = pa[qargs].error if pa[qargs] is not None else None
            eb = pb[qargs].error if pb[qargs] is not None else None
            if ea != eb:
                return False
    return True


def prepare_context(
    client: QosHalClient, native_target, native_timestamp, local_topology, local_calibration, meta: dict
) -> dict:
    """Fetch topology + calibration once through the client and build
    the daemon-path targets from that snapshot; build the local targets
    from the harness's own provider backend (local_topology and
    local_calibration come from the production extraction code run on
    it, bypassing the daemon)."""
    topology = client.get_topology()
    calibration = client.get_calibration()

    reconstructed = build_target(topology, calibration)
    topology_only = build_target(topology, strip_calibration(calibration))
    reconstructed_local = build_target(local_topology, local_calibration)
    oracle_durations = add_native_timing(reconstructed_local, native_target)
    oracle_control_flow, cf_added, cf_failed = add_native_only_operations(
        reconstructed_local, native_target, only_global=True
    )
    oracle_full, full_added, full_failed = add_native_only_operations(
        oracle_durations, native_target, only_global=False
    )
    meta["oracle_operations"] = {
        "control_flow_added": cf_added, "control_flow_failed": cf_failed,
        "full_added": full_added, "full_failed": full_failed,
    }

    # The public client path must produce the same Target as the one
    # we score, otherwise we would be measuring something else.
    meta["client_get_target_matches"] = targets_equivalent(client.get_target(), reconstructed)

    meta["backend_name"] = topology.backend_name
    meta["num_qubits"] = topology.num_qubits
    meta["native_calibration_timestamp"] = str(native_timestamp)
    meta["daemon_calibration_timestamp"] = str(calibration.timestamp)
    meta["calibration_timestamps_match"] = str(native_timestamp) == str(calibration.timestamp)
    meta["local_calibration_timestamp"] = str(local_calibration.timestamp)
    meta["local_timestamp_matches_native"] = str(native_timestamp) == str(local_calibration.timestamp)
    meta["target_discrepancy"] = {
        "native_vs_reconstructed": target_discrepancy(native_target, reconstructed),
        "native_vs_reconstructed_local": target_discrepancy(native_target, reconstructed_local),
        "reconstructed_local_vs_reconstructed": target_discrepancy(reconstructed_local, reconstructed),
    }
    meta["duration_coverage"] = {
        "native": duration_coverage(native_target),
        "reconstructed": duration_coverage(reconstructed),
    }
    meta["basis_gates_exposed"] = list(topology.basis_gates)
    meta["native_operation_names"] = sorted(native_target.operation_names)
    meta["control_flow_exposed"] = list(topology.control_flow_operations)
    meta["native_ops_not_exposed"] = sorted(
        set(native_target.operation_names) - set(topology.basis_gates) - set(topology.control_flow_operations)
    )

    return {
        "targets": {
            "native": native_target, "reconstructed": reconstructed,
            "reconstructed_local": reconstructed_local, "oracle_durations": oracle_durations,
            "oracle_control_flow": oracle_control_flow, "oracle_full": oracle_full,
            "topology_only": topology_only, "native_reseed": native_target,
        },
        "native": native_target,
    }


def context_ibm(args, meta: dict) -> dict:
    from qiskit_ibm_runtime import QiskitRuntimeService

    client = QosHalClient(args.socket)
    client.connect()
    client.connect_backend(args.backend)
    name = client.get_topology().backend_name

    service = QiskitRuntimeService(
        channel="ibm_quantum_platform",
        token=os.environ["QOS_IBM_TOKEN"],
        instance=os.environ["QOS_IBM_INSTANCE"],
    )
    provider_backend = service.backend(name)

    # The production extraction code, run directly on this harness's own
    # provider backend object (no daemon, no cache, no JSON).
    from qos_hal.ibm.ibm_backend import IBMBackend

    local = IBMBackend()
    local._service, local._backend = service, provider_backend
    ctx = prepare_context(
        client, provider_backend.target, provider_backend.properties().last_update_date,
        local.get_topology(), local.get_calibration(), meta,
    )
    client.close()
    return ctx


def context_simulated(args, meta: dict) -> dict:
    """Run the real daemon stack (server, dispatch, cache, IBMBackend
    extraction code) in-process against a simulated provider device."""
    from experiments.simulated import CALIBRATION_TIMESTAMP, SimulatedIBMBackend
    from qos_hal.cached_backend import CachedBackend
    from qos_hal.daemon.dispatch import make_dispatcher
    from qos_hal.daemon.server import DaemonServer

    backend = SimulatedIBMBackend()
    sock_path = os.path.join(tempfile.mkdtemp(prefix="qos_hal_exp_"), "sim.sock")
    server = DaemonServer(sock_path, make_dispatcher(CachedBackend(backend, calibration_ttl_seconds=0.0)))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    deadline = time.monotonic() + 5
    client = QosHalClient(sock_path)
    while True:
        try:
            client.connect()
            break
        except Exception:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)
    client.connect_backend()

    ctx = prepare_context(
        client, backend._provider_backend.target, CALIBRATION_TIMESTAMP,
        backend.get_topology(), backend.get_calibration(), meta,
    )
    client.close()
    server.stop()
    return ctx


# ---- Per-case work -------------------------------------------------------

def _init_worker(ctx: dict) -> None:
    global _CTX
    _CTX = ctx


def _run_case(task: tuple[str, int, int]) -> list[dict]:
    circuit_id, opt_level, seed = task
    bc: BenchmarkCircuit = _CTX["circuits"][circuit_id]
    native = _CTX["native"]
    transpiled = {}
    rows = []

    for arm in ARMS:
        row = {
            "family": bc.family, "n_qubits": bc.n_qubits, "circuit_id": circuit_id,
            "opt_level": opt_level, "seed": seed, "arm": arm,
        }
        started = time.perf_counter()
        try:
            arm_seed = seed + NOISE_FLOOR_SEED_OFFSET if arm == "native_reseed" else seed
            tqc = transpile(bc.circuit, target=_CTX["targets"][arm], optimization_level=opt_level, seed_transpiler=arm_seed)
            row["transpile_seconds"] = round(time.perf_counter() - started, 4)
            m = compute_metrics(tqc, native)
            transpiled[arm] = tqc
            row.update(
                depth=m.depth, two_qubit_gates=m.two_qubit_gates, total_ops=m.total_ops,
                log_esp=m.log_esp, esp=m.esp, ops_without_error_data=m.ops_without_error_data,
                isa_valid=m.isa_valid, isa_invalid_ops=m.isa_invalid_ops, error="",
            )
        except Exception as e:  # keep going; a failure is itself a result
            row["transpile_seconds"] = round(time.perf_counter() - started, 4)
            row["error"] = f"{type(e).__name__}: {e}"[:300]
        rows.append(row)

    for row in rows:
        if row["arm"] != "native" and "native" in transpiled and row["arm"] in transpiled:
            row["identical_to_native"] = circuits_identical(transpiled["native"], transpiled[row["arm"]])
            row["same_up_to_phase"] = same_circuit_up_to_phase(transpiled["native"], transpiled[row["arm"]])
    return rows


# ---- Statistics ----------------------------------------------------------

def bootstrap_median_ci(values, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], dtype=float)
    if len(v) == 0:
        return (math.nan, math.nan, math.nan)
    rng = np.random.default_rng(seed)
    meds = np.median(v[rng.integers(0, len(v), size=(n_boot, len(v)))], axis=1)
    return float(np.median(v)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def summarize(rows: list[dict]) -> list[dict]:
    """Paired comparison against the native arm, per circuit and opt level."""
    by_key: dict = {}
    for r in rows:
        by_key.setdefault((r["circuit_id"], r["opt_level"], r["seed"]), {})[r["arm"]] = r

    cases = sorted({(r["family"], r["n_qubits"], r["circuit_id"], r["opt_level"]) for r in rows})
    out = []
    for family, n, cid, opt in cases:
        seeds = sorted(s for (c, o, s) in by_key if c == cid and o == opt)
        for arm in COMPARED_ARMS:
            d_depth, d_2q, d_esp, ident, same, valid, n_ok = [], [], [], [], [], [], 0
            for s in seeds:
                pair = by_key[(cid, opt, s)]
                a, b = pair.get("native"), pair.get(arm)
                if not a or not b or a.get("error") or b.get("error"):
                    continue
                n_ok += 1
                d_depth.append(b["depth"] - a["depth"])
                d_2q.append(b["two_qubit_gates"] - a["two_qubit_gates"])
                d_esp.append(b["log_esp"] - a["log_esp"])
                ident.append(bool(b.get("identical_to_native")))
                same.append(bool(b.get("same_up_to_phase")))
                valid.append(bool(b["isa_valid"]))
            row = {"family": family, "n_qubits": n, "circuit_id": cid, "opt_level": opt, "arm": arm, "n_paired": n_ok}
            for label, vals in (("depth", d_depth), ("two_qubit", d_2q), ("log_esp", d_esp)):
                med, lo, hi = bootstrap_median_ci(vals)
                row[f"d_{label}_median"], row[f"d_{label}_ci_lo"], row[f"d_{label}_ci_hi"] = med, lo, hi
            row["identical_fraction"] = float(np.mean(ident)) if ident else math.nan
            row["same_up_to_phase_fraction"] = float(np.mean(same)) if same else math.nan
            row["isa_valid_fraction"] = float(np.mean(valid)) if valid else math.nan
            out.append(row)
    return out


# ---- Output --------------------------------------------------------------

def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def make_figures(summary: list[dict], out_dir: Path) -> list[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figures")
        return []

    paths = []
    opts = sorted({r["opt_level"] for r in summary})
    ids = sorted({r["circuit_id"] for r in summary}, key=lambda c: (c.split("_")[0], int(c.split("_")[1])))
    for metric, title, fname in (
        ("two_qubit", "Two-qubit gate count: difference from native (lower is better)", "fig_two_qubit.png"),
        ("log_esp", "log ESP: difference from native (higher is better)", "fig_log_esp.png"),
    ):
        fig, axes = plt.subplots(len(opts), 1, figsize=(max(8, 0.9 * len(ids)), 3.4 * len(opts)), squeeze=False)
        for ax, opt in zip(axes[:, 0], opts):
            arm_labels = (
                ("reconstructed", "reconstructed (daemon)"), ("reconstructed_local", "reconstructed (same snapshot)"),
                ("oracle_durations", "+ durations (oracle)"), ("oracle_control_flow", "+ control flow (oracle)"),
                ("oracle_full", "+ everything (oracle)"), ("topology_only", "topology only"),
                ("native_reseed", "native, new seed (noise floor)"),
            )
            width = 0.8 / len(arm_labels)
            for k, (arm, label) in enumerate(arm_labels):
                med, lo, hi = [], [], []
                for cid in ids:
                    r = next((x for x in summary if x["circuit_id"] == cid and x["opt_level"] == opt and x["arm"] == arm), None)
                    m = r[f"d_{metric}_median"] if r else math.nan
                    med.append(m)
                    lo.append(m - r[f"d_{metric}_ci_lo"] if r else 0)
                    hi.append(r[f"d_{metric}_ci_hi"] - m if r else 0)
                xs = np.arange(len(ids)) + (k - (len(arm_labels) - 1) / 2) * width
                ax.bar(xs, med, width, yerr=[lo, hi], capsize=2, label=label)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_xticks(np.arange(len(ids)))
            ax.set_xticklabels(ids, rotation=45, ha="right")
            ax.set_title(f"optimization level {opt}")
            ax.legend(fontsize=7)
        fig.suptitle(title)
        fig.tight_layout()
        p = out_dir / fname
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)
    return paths


def print_summary(summary: list[dict]) -> None:
    print(f"\n{'circuit':<12}{'opt':>4}  {'arm':<20}{'n':>3}  {'d2Q':>7}{'dDepth':>8}{'dlogESP':>10}  {'strict':>6}{'~same':>7}{'ISA ok':>8}")
    for r in summary:
        print(
            f"{r['circuit_id']:<12}{r['opt_level']:>4}  {r['arm']:<20}{r['n_paired']:>3}  "
            f"{r['d_two_qubit_median']:>7.1f}{r['d_depth_median']:>8.1f}{r['d_log_esp_median']:>10.4f}  "
            f"{r['identical_fraction']:>6.0%}{r['same_up_to_phase_fraction']:>7.0%}{r['isa_valid_fraction']:>8.0%}"
        )


# ---- Main ----------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="T1 fidelity experiment")
    p.add_argument("--mode", choices=["ibm", "simulated"], default="ibm")
    p.add_argument("--socket", default="/tmp/qos_hal.sock", help="daemon socket (ibm mode)")
    p.add_argument("--backend", default=None, help="IBM backend name; default lets the daemon pick least_busy")
    p.add_argument("--families", nargs="*", default=None)
    p.add_argument("--max-qubits", type=int, default=None)
    p.add_argument("--opt-levels", nargs="+", type=int, default=[1, 3])
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", default=None)
    p.add_argument("--quick", action="store_true", help="3 seeds, ghz+qft up to 10 qubits")
    args = p.parse_args(argv)
    if args.quick:
        args.seeds, args.families, args.max_qubits = 3, ["ghz", "qft"], 10
    return args


def main(argv=None) -> Path:
    args = parse_args(argv)
    started = datetime.now(timezone.utc)
    meta = {
        "started_utc": started.isoformat(), "mode": args.mode, "args": vars(args),
        "python": platform.python_version(), "qiskit": qiskit.__version__,
    }

    ctx = context_simulated(args, meta) if args.mode == "simulated" else context_ibm(args, meta)
    if not meta["calibration_timestamps_match"]:
        print("WARNING: daemon and native calibration timestamps differ -- "
              "the daemon may be serving cached calibration (set QOS_CALIBRATION_TTL_SECONDS=0).")
    if not meta["local_timestamp_matches_native"]:
        print("WARNING: the harness's own backend object reports a different calibration timestamp "
              "than the native Target source; reconstructed_local is not a same-snapshot control.")
    if not meta["client_get_target_matches"]:
        print("WARNING: client.get_target() differs from the Target scored in this run.")

    suite = build_suite(args.families, min(args.max_qubits or 10**9, meta["num_qubits"]))
    ctx["circuits"] = {bc.circuit_id: bc for bc in suite}
    tasks = [(bc.circuit_id, opt, s) for bc in suite for opt in args.opt_levels for s in range(args.seeds)]
    print(f"{meta['backend_name']}: {len(suite)} circuits x {len(args.opt_levels)} opt levels x {args.seeds} seeds "
          f"= {len(tasks)} cases x {len(ARMS)} arms (incl. noise-floor control)")

    rows: list[dict] = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(ctx,)) as pool:
            for i, case_rows in enumerate(pool.map(_run_case, tasks, chunksize=1), 1):
                rows.extend(case_rows)
                if i % 10 == 0 or i == len(tasks):
                    print(f"  {i}/{len(tasks)} cases", flush=True)
    else:
        _init_worker(ctx)
        for i, task in enumerate(tasks, 1):
            rows.extend(_run_case(task))
            if i % 10 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} cases", flush=True)

    out_dir = Path(args.out) if args.out else Path("experiments/results") / f"{started:%Y%m%d_%H%M%S}_{meta['backend_name']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows)
    write_csv(out_dir / "results.csv", rows, ROW_FIELDS)
    write_csv(out_dir / "summary.csv", summary, list(summary[0].keys()) if summary else [])
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    meta["failed_cases"] = sum(1 for r in rows if r.get("error"))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    figures = make_figures(summary, out_dir)

    print_summary(summary)
    print(f"\nfailed transpiles: {meta['failed_cases']}  |  native ops not exposed to the client: {meta['native_ops_not_exposed']}")
    print(f"results written to {out_dir} ({len(figures)} figures)")
    return out_dir


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
