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
    # Control-flow instructions are filtered out before reaching the client.
    assert "if_else" in meta["native_ops_not_exposed"]
