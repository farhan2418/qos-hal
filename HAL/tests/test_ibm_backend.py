"""
Unit tests for qos_hal.ibm.ibm_backend's basis_gates filtering.

IBMBackend itself needs real IBM credentials to construct (connect() talks
to QiskitRuntimeService), so it isn't exercised end-to-end here. What IS
unit-testable without any of that is _filter_translatable_gates(), the
pure function get_topology() uses to turn a real Target's raw
operation_names into something safe to hand to qiskit.transpile()'s
basis_gates= argument — see the module-level comment in ibm_backend.py
for the full "basis_gates vs target" design history this resolves.
"""

import pytest

from qos_hal.ibm.ibm_backend import _filter_translatable_gates


def test_keeps_real_gate_names():
    names = ["rz", "sx", "x", "cx", "ecr", "id"]
    assert _filter_translatable_gates(names) == names


def test_keeps_measure_delay_reset():
    """These aren't "gates" in the strict sense, but Qiskit's own standard
    gate name mapping includes them, and transpile() needs them present —
    dropping them would break any circuit that measures or has timing."""
    names = ["measure", "delay", "reset"]
    assert _filter_translatable_gates(names) == names


def test_drops_dynamic_circuits_control_flow_ops():
    """The concrete failure mode this fix exists for: real IBM backends'
    target.operation_names includes control-flow instructions that
    transpile()'s BasisTranslator has no equivalence-library entry for at
    all -- passing them straight through as basis_gates broke real
    transpilation."""
    names = ["rz", "sx", "cx", "if_else", "while_loop", "for_loop", "switch_case", "break_loop", "continue_loop"]
    assert _filter_translatable_gates(names) == ["rz", "sx", "cx"]


def test_drops_unrecognized_vendor_internal_names():
    """Standing in for the real "xslow"-style names found during earlier
    manual verification against real hardware -- anything not in
    Qiskit's own standard gate name mapping gets dropped, whatever it's
    called."""
    names = ["rz", "sx", "x", "cx", "xslow", "some_future_vendor_op"]
    assert _filter_translatable_gates(names) == ["rz", "sx", "x", "cx"]


def test_preserves_input_order():
    names = ["cx", "measure", "rz", "if_else", "sx"]
    assert _filter_translatable_gates(names) == ["cx", "measure", "rz", "sx"]


def test_empty_input():
    assert _filter_translatable_gates([]) == []


def test_all_filtered_out():
    assert _filter_translatable_gates(["if_else", "while_loop"]) == []


# ---- control flow, dt and durations (real extraction code, simulated device) ----

import math

from experiments.simulated import SimulatedIBMBackend
from qos_hal.control_flow import CONTROL_FLOW_CLASSES


def _connected_simulated():
    backend = SimulatedIBMBackend()
    backend.connect()
    return backend


def test_topology_reports_control_flow_and_dt_but_keeps_them_out_of_basis_gates():
    backend = _connected_simulated()
    topo = backend.get_topology()
    assert "if_else" in topo.control_flow_operations
    assert topo.control_flow_operations == sorted(topo.control_flow_operations)
    assert not set(topo.control_flow_operations) & set(topo.basis_gates)
    assert topo.dt == backend._provider_backend.target.dt


def test_calibration_durations_mirror_gate_error_keys():
    backend = _connected_simulated()
    cal = backend.get_calibration()
    assert set(cal.gate_durations) == set(cal.gate_errors)
    target = backend._provider_backend.target
    qargs = next(iter(target["cz"]))  # a real edge of this device's coupling map
    key = "cz_" + "_".join(map(str, qargs))
    assert cal.gate_durations[key] == pytest.approx(target["cz"][qargs].duration)


def test_calibration_missing_duration_is_nan_not_omitted():
    backend = _connected_simulated()
    cal = backend.get_calibration()
    missing = [k for k, v in cal.gate_durations.items() if math.isnan(v)]
    # The simulated device has operations without a duration (same as real
    # hardware, where about 7% of pairs have none); they must stay present.
    assert missing, "expected at least one operation without a duration"


def test_control_flow_table_matches_the_classes_a_real_target_registers():
    """CONTROL_FLOW_CLASSES must agree with what Qiskit itself registers, or
    the client would rebuild a different Target than the backend reported."""
    target = _connected_simulated()._provider_backend.target
    for name in target.operation_names:
        op = target.operation_from_name(name)
        if isinstance(op, type):
            assert CONTROL_FLOW_CLASSES.get(name) is op, name
