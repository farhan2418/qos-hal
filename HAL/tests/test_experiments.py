"""Tests for the T1 experiment harness (metrics, statistics, simulated end-to-end)."""

import math

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.transpiler import InstructionProperties, Target
from qiskit.circuit.library import CZGate, Measure, RZGate, SXGate

from experiments.circuits import build_suite
from experiments.metrics import compute_metrics, same_circuit_up_to_phase
from experiments.run_fidelity import (
    bootstrap_median_ci,
    main,
    strip_calibration,
    summarize,
)
from qos_hal.backend import CalibrationData
from datetime import datetime


@pytest.fixture
def tiny_target():
    t = Target(num_qubits=3)
    t.add_instruction(RZGate(Parameter("t")), {(q,): InstructionProperties(error=0.0) for q in range(3)})
    t.add_instruction(SXGate(), {(q,): InstructionProperties(error=0.001) for q in range(3)})
    t.add_instruction(CZGate(), {(0, 1): InstructionProperties(error=0.01), (1, 0): InstructionProperties(error=0.01)})
    t.add_instruction(Measure(), {(q,): InstructionProperties(error=0.02) for q in range(3)})
    return t


def test_esp_is_product_of_one_minus_error(tiny_target):
    qc = QuantumCircuit(2, 2)
    qc.sx(0)
    qc.cz(0, 1)
    qc.measure([0, 1], [0, 1])
    m = compute_metrics(qc, tiny_target)
    assert m.esp == pytest.approx((1 - 0.001) * (1 - 0.01) * (1 - 0.02) ** 2)
    assert m.log_esp == pytest.approx(math.log(m.esp))
    assert m.isa_valid
    assert m.two_qubit_gates == 1


def test_unsupported_operation_is_flagged_not_isa_valid(tiny_target):
    qc = QuantumCircuit(2)
    qc.cx(0, 1)  # the target only has cz
    m = compute_metrics(qc, tiny_target)
    assert not m.isa_valid
    assert m.isa_invalid_ops == 1


def test_operation_on_unconnected_pair_is_not_isa_valid(tiny_target):
    qc = QuantumCircuit(3)
    qc.cz(0, 2)  # cz exists, but not on this pair
    assert not compute_metrics(qc, tiny_target).isa_valid


def test_barrier_is_ignored(tiny_target):
    qc = QuantumCircuit(2)
    qc.sx(0)
    qc.barrier()
    assert compute_metrics(qc, tiny_target).total_ops == 1


def test_same_up_to_phase_accepts_angle_wrapping():
    a = QuantumCircuit(1)
    a.rz(math.pi, 0)
    b = QuantumCircuit(1)
    b.rz(-math.pi, 0)
    assert a != b
    assert same_circuit_up_to_phase(a, b)


def test_same_up_to_phase_rejects_different_qubits_or_gates():
    a = QuantumCircuit(2)
    a.sx(0)
    b = QuantumCircuit(2)
    b.sx(1)
    c = QuantumCircuit(2)
    c.x(0)
    assert not same_circuit_up_to_phase(a, b)
    assert not same_circuit_up_to_phase(a, c)


def test_bootstrap_ci_brackets_the_median_and_ignores_nonfinite():
    med, lo, hi = bootstrap_median_ci([1.0, 2.0, 3.0, 4.0, 5.0, math.nan, -math.inf])
    assert med == 3.0
    assert lo <= med <= hi
    assert all(math.isnan(x) for x in bootstrap_median_ci([]))


def test_strip_calibration_makes_everything_unknown():
    cal = CalibrationData(
        backend_name="x", timestamp=datetime(2026, 1, 1),
        gate_errors={"cz_0_1": 0.01}, readout_errors={0: 0.02}, t1_seconds={0: 1e-4}, t2_seconds={0: 1e-4},
    )
    stripped = strip_calibration(cal)
    assert math.isnan(stripped.gate_errors["cz_0_1"])
    assert math.isnan(stripped.readout_errors[0])
    assert math.isnan(stripped.t1_seconds[0])


def test_summarize_pairs_arms_against_native_by_seed():
    def row(arm, seed, two_q, log_esp, same=True):
        return {
            "family": "ghz", "n_qubits": 5, "circuit_id": "ghz_5", "opt_level": 1, "seed": seed, "arm": arm,
            "depth": 10, "two_qubit_gates": two_q, "log_esp": log_esp, "isa_valid": True, "error": "",
            "identical_to_native": same, "same_up_to_phase": same,
        }

    rows = []
    for seed in range(4):
        rows.append(row("native", seed, 4, -0.10))
        rows.append(row("reconstructed", seed, 6, -0.15, same=False))
    out = summarize(rows)
    rec = next(r for r in out if r["arm"] == "reconstructed")
    assert rec["n_paired"] == 4
    assert rec["d_two_qubit_median"] == 2
    assert rec["d_log_esp_median"] == pytest.approx(-0.05)
    assert rec["identical_fraction"] == 0.0
    assert rec["isa_valid_fraction"] == 1.0


def test_suite_respects_size_and_family_filters():
    suite = build_suite(families=["ghz", "qft"], max_qubits=10)
    assert {bc.family for bc in suite} == {"ghz", "qft"}
    assert max(bc.n_qubits for bc in suite) == 10


def test_simulated_end_to_end_run_writes_all_outputs(tmp_path):
    """Whole pipeline through the real daemon stack on a simulated device."""
    out = main(["--mode", "simulated", "--families", "ghz", "--max-qubits", "5",
                "--opt-levels", "1", "--seeds", "2", "--out", str(tmp_path)])
    assert (out / "results.csv").exists()
    assert (out / "summary.csv").exists()
    assert (out / "meta.json").exists()
    import json
    meta = json.loads((out / "meta.json").read_text())
    assert meta["client_get_target_matches"] is True
    assert meta["calibration_timestamps_match"] is True
    assert meta["failed_cases"] == 0
    # Control flow is reported separately from basis gates, not dropped.
    assert "if_else" not in meta["basis_gates_exposed"]
    # Same-snapshot control: the harness's own backend object agrees with native.
    assert meta["local_timestamp_matches_native"] is True
    disc = meta["target_discrepancy"]
    assert disc["native_vs_reconstructed"]["pairs_with_different_error"] == 0
    assert disc["reconstructed_local_vs_reconstructed"]["pairs_with_different_error"] == 0
    # The reconstruction now carries durations, dt and control flow, so
    # nothing the native Target has is missing from it.
    assert meta["duration_coverage"]["reconstructed"]["with_duration"] == meta["duration_coverage"]["native"]["with_duration"]
    assert meta["duration_coverage"]["reconstructed"]["dt"] == meta["duration_coverage"]["native"]["dt"]
    assert disc["native_vs_reconstructed"]["pairs_with_different_duration"] == 0
    assert "if_else" in meta["control_flow_exposed"]
    assert meta["native_ops_not_exposed"] == []
    assert meta["oracle_operations"]["full_failed"] == []

    # The completeness check: durations plus every native-only operation
    # reproduce the native transpilation exactly. If this ever fails, the
    # reconstruction is missing something the oracle arms do not cover.
    import csv
    with open(out / "summary.csv") as f:
        rows = list(csv.DictReader(f))
    full = [r for r in rows if r["arm"] == "oracle_full"]
    assert full and all(float(r["identical_fraction"]) == 1.0 for r in full)
    # The point of carrying durations and control flow: on the simulated
    # device the reconstructed Target now reproduces native exactly.
    rec = [r for r in rows if r["arm"] == "reconstructed"]
    assert rec and all(float(r["identical_fraction"]) == 1.0 for r in rec)
    # The daemon path and the same-snapshot local path agree when snapshots match.
    for r in (r for r in rows if r["arm"] == "reconstructed"):
        local = next(x for x in rows if x["arm"] == "reconstructed_local" and x["circuit_id"] == r["circuit_id"]
                     and x["opt_level"] == r["opt_level"])
        assert r["d_log_esp_median"] == local["d_log_esp_median"]


# ---- target_tools ---------------------------------------------------------

from qiskit.circuit.controlflow import IfElseOp
from experiments.target_tools import (
    add_native_only_operations,
    add_native_timing,
    duration_coverage,
    target_discrepancy,
)


def _target(error_cz=0.01, duration=None, with_if_else=False, dt=None):
    t = Target(num_qubits=3, dt=dt)
    t.add_instruction(SXGate(), {(q,): InstructionProperties(error=0.001, duration=duration) for q in range(3)})
    t.add_instruction(CZGate(), {(0, 1): InstructionProperties(error=error_cz, duration=duration)})
    if with_if_else:
        t.add_instruction(IfElseOp, name="if_else")
    return t


def test_discrepancy_zero_for_identical_targets():
    d = target_discrepancy(_target(), _target())
    assert d["pairs_compared"] == 4
    assert d["pairs_with_different_error"] == 0
    assert d["max_abs_error_diff"] == 0.0


def test_discrepancy_counts_and_sizes_differences():
    d = target_discrepancy(_target(error_cz=0.01), _target(error_cz=0.03))
    assert d["pairs_with_different_error"] == 1
    assert d["max_abs_error_diff"] == pytest.approx(0.02)
    assert d["by_operation"]["cz"]["differs"] == 1
    assert d["by_operation"]["sx"]["differs"] == 0


def test_discrepancy_lists_operations_only_on_one_side():
    d = target_discrepancy(_target(with_if_else=True), _target())
    assert d["operations_only_in_first"] == ["if_else"]


def test_discrepancy_one_sided_missing_value_counts_as_difference():
    a = Target(num_qubits=1)
    a.add_instruction(SXGate(), {(0,): InstructionProperties(error=0.001)})
    b = Target(num_qubits=1)
    b.add_instruction(SXGate(), {(0,): InstructionProperties(error=None)})
    d = target_discrepancy(a, b)
    assert d["pairs_with_different_error"] == 1
    assert d["pairs_where_one_side_has_no_value"] == 1


def test_add_native_timing_copies_durations_dt_and_keeps_errors():
    native = _target(duration=3.5e-8, dt=2e-10)
    bare = _target(duration=None, dt=None)
    out = add_native_timing(bare, native)
    assert out["sx"][(0,)].duration == 3.5e-8
    assert out["sx"][(0,)].error == pytest.approx(0.001)
    assert out.dt == 2e-10
    assert duration_coverage(bare)["with_duration"] == 0
    assert duration_coverage(out)["with_duration"] == 4


def test_add_native_only_operations_global_only_adds_control_flow():
    native = _target(with_if_else=True)
    bare = _target()
    out, added, failed = add_native_only_operations(bare, native, only_global=True)
    assert added == ["if_else"] and failed == []
    assert "if_else" in out.operation_names
    assert "if_else" not in bare.operation_names  # input not mutated


def test_add_native_only_operations_reports_failures_instead_of_raising():
    native = _target()
    bare = Target(num_qubits=3)
    bare.add_instruction(SXGate(), {(q,): InstructionProperties() for q in range(3)})
    out, added, failed = add_native_only_operations(bare, native, only_global=False)
    assert "cz" in added and failed == []
