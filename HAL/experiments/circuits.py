"""
Benchmark circuit families for the fidelity experiment (T1).

Every circuit measures all qubits, so readout error enters the success
estimate. Circuit *generation* seeds are fixed per circuit (they define
which circuit it is); transpiler seeds are a separate axis handled by
the runner.

Families:
  - ghz:    linear connectivity (best case for routing)
  - qft:    all-to-all controlled phases (routing-heavy)
  - random: Qiskit random circuits, depth equal to qubit count
  - qaoa:   one QAOA layer on a complete weighted graph, the dense
            structure a portfolio-optimization cost Hamiltonian has
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.random import random_circuit

GENERATION_SEED = 20261209


@dataclass(frozen=True)
class BenchmarkCircuit:
    family: str
    n_qubits: int
    circuit: QuantumCircuit

    @property
    def circuit_id(self) -> str:
        return f"{self.family}_{self.n_qubits}"


def ghz(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n, name=f"ghz_{n}")
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.measure_all()
    return qc


def qft(n: int) -> QuantumCircuit:
    """Textbook QFT built by hand (controlled-phase ladder plus swaps),
    so it does not depend on which QFT class a Qiskit version ships."""
    qc = QuantumCircuit(n, name=f"qft_{n}")
    for j in range(n):
        qc.h(j)
        for k in range(j + 1, n):
            qc.cp(math.pi / 2 ** (k - j), k, j)
    for i in range(n // 2):
        qc.swap(i, n - 1 - i)
    qc.measure_all()
    return qc


def random_depth_n(n: int) -> QuantumCircuit:
    qc = random_circuit(n, n, max_operands=2, measure=True, seed=GENERATION_SEED + n)
    qc.name = f"random_{n}"
    return qc


def qaoa_dense(n: int) -> QuantumCircuit:
    """One QAOA layer on the complete graph K_n with seeded random weights."""
    rng = np.random.default_rng(GENERATION_SEED + n)
    gamma, beta = 0.7, 0.4
    qc = QuantumCircuit(n, name=f"qaoa_{n}")
    qc.h(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            w = float(rng.uniform(0.2, 1.0))
            qc.rzz(2 * gamma * w, i, j)
    for q in range(n):
        qc.rx(2 * beta, q)
    qc.measure_all()
    return qc


FAMILIES: dict[str, tuple[Callable[[int], QuantumCircuit], tuple[int, ...]]] = {
    "ghz": (ghz, (5, 10, 20)),
    "qft": (qft, (5, 10, 20)),
    "random": (random_depth_n, (5, 10, 20)),
    "qaoa": (qaoa_dense, (5, 10, 15)),
}


def build_suite(families: list[str] | None = None, max_qubits: int | None = None) -> list[BenchmarkCircuit]:
    """The full benchmark set, optionally restricted by family or size
    (a device smaller than a circuit simply skips it)."""
    suite = []
    for name, (factory, sizes) in FAMILIES.items():
        if families is not None and name not in families:
            continue
        for n in sizes:
            if max_qubits is not None and n > max_qubits:
                continue
            suite.append(BenchmarkCircuit(name, n, factory(n)))
    return suite
