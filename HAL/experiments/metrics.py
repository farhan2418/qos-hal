"""
Metrics for comparing transpiled circuits.

Estimated success probability (ESP) is always computed from the
*native* provider Target, for every arm, so no arm is graded by its own
error model. A circuit's ESP is the product over its operations of
(1 - error) on the physical qubits it landed on; it is reported as
log-ESP to avoid underflow on deep circuits.

ISA validity asks whether every operation (name, qubits, parameters) is
accepted by the native Target. That is the property that decides whether
a circuit transpiled against the reconstructed Target could actually be
submitted to the device.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from qiskit import QuantumCircuit
from qiskit.transpiler import Target

# Directives that carry no physical error and are not hardware operations.
_SKIP = {"barrier"}


@dataclass(frozen=True)
class CircuitMetrics:
    depth: int
    two_qubit_gates: int
    total_ops: int
    log_esp: float
    esp: float
    ops_without_error_data: int
    isa_valid: bool
    isa_invalid_ops: int


def _physical_qubits(circuit: QuantumCircuit, instruction) -> tuple[int, ...]:
    return tuple(circuit.find_bit(q).index for q in instruction.qubits)


def _error_of(target: Target, name: str, qargs: tuple[int, ...]) -> float | None:
    """Native error for an operation, or None when the Target has no
    value (unsupported operation, or supported with no error recorded)."""
    if name not in target:
        return None
    props = target[name]
    entry = props.get(qargs)
    if entry is None:
        entry = props.get(None)
    if entry is None or entry.error is None:
        return None
    return entry.error


def compute_metrics(circuit: QuantumCircuit, native_target: Target) -> CircuitMetrics:
    log_esp = 0.0
    missing = 0
    invalid = 0
    total = 0

    for inst in circuit.data:
        op = inst.operation
        if op.name in _SKIP:
            continue
        total += 1
        qargs = _physical_qubits(circuit, inst)

        try:
            supported = native_target.instruction_supported(op.name, qargs, parameters=list(op.params))
        except Exception:
            supported = False
        if not supported:
            invalid += 1

        err = _error_of(native_target, op.name, qargs)
        if err is None:
            missing += 1
        elif err >= 1.0:
            log_esp = -math.inf
        else:
            log_esp += math.log1p(-err)

    return CircuitMetrics(
        depth=circuit.depth(),
        two_qubit_gates=circuit.num_nonlocal_gates(),
        total_ops=total,
        log_esp=log_esp,
        esp=math.exp(log_esp) if log_esp != -math.inf else 0.0,
        ops_without_error_data=missing,
        isa_valid=invalid == 0,
        isa_invalid_ops=invalid,
    )


def circuits_identical(a: QuantumCircuit, b: QuantumCircuit) -> bool:
    """Strict equality: Qiskit's own circuit comparison."""
    try:
        return a == b
    except Exception:
        return False


def _angle_close(p: float, q: float, tol: float) -> bool:
    """Equal modulo 2*pi. Rotation angles that differ by 2*pi are the
    same rotation up to a global phase."""
    diff = (p - q + math.pi) % (2 * math.pi) - math.pi
    return abs(diff) < tol


def same_circuit_up_to_phase(a: QuantumCircuit, b: QuantumCircuit, tol: float = 1e-9) -> bool:
    """True when two transpiled circuits apply the same gates, in the
    same order, on the same physical qubits, with rotation angles equal
    modulo 2*pi. Global phase is ignored: it has no physical effect.

    Two transpilations that differ only in how an angle is written
    (e.g. rz(pi) versus rz(-pi), with the global phase shifted to
    compensate) compare as different under strict equality but as the
    same circuit here. This is the comparison that answers 'did the
    transpiler make the same layout, routing and synthesis decisions'.
    """
    if len(a.data) != len(b.data):
        return False
    for ia, ib in zip(a.data, b.data):
        if ia.operation.name != ib.operation.name:
            return False
        if _physical_qubits(a, ia) != _physical_qubits(b, ib):
            return False
        pa, pb = ia.operation.params, ib.operation.params
        if len(pa) != len(pb):
            return False
        try:
            if not all(_angle_close(float(x), float(y), tol) for x, y in zip(pa, pb)):
                return False
        except (TypeError, ValueError):
            return False
    return True
