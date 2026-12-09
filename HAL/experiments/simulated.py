"""
A simulated provider for dry-running the experiment without IBM access.

SimulatedIBMBackend subclasses the real IBMBackend and replaces only
connect(), so everything downstream of "I have a provider backend
object" is the production code path: IBMBackend.get_topology() (gate
filtering, coupling-map extraction) and IBMBackend.get_calibration()
(error extraction, NaN handling). The simulated device is a Qiskit
GenericBackendV2 with a heavy-hex coupling map, a cz/rz/sx/x/id basis,
random per-gate errors, instruction durations, and control-flow
instructions that the gate filter must drop -- enough structure for the
native Target to differ from the reconstructed one the way a real
device's does.

Numbers produced against this device validate the harness only; they
say nothing about real hardware.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from types import SimpleNamespace

from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap

from qos_hal.backend import BackendConnectionError
from qos_hal.ibm.ibm_backend import IBMBackend

CALIBRATION_TIMESTAMP = datetime(2026, 12, 9, 6, 0, 0, tzinfo=timezone.utc)


class _SimulatedProperties:
    """The subset of BackendProperties that IBMBackend.get_calibration() reads."""

    last_update_date = CALIBRATION_TIMESTAMP

    def __init__(self, target):
        self._target = target

    def readout_error(self, q):
        return self._target["measure"][(q,)].error

    def t1(self, q):
        return self._target.qubit_properties[q].t1

    def t2(self, q):
        return self._target.qubit_properties[q].t2


class SimulatedProviderBackend:
    """Stands in for a qiskit-ibm-runtime backend object."""

    def __init__(self, distance: int = 5, seed: int = 7):
        coupling = CouplingMap.from_heavy_hex(distance, bidirectional=True)
        self._generic = GenericBackendV2(
            num_qubits=coupling.size(),
            basis_gates=["cz", "id", "rz", "sx", "x"],
            coupling_map=coupling,
            control_flow=True,
            seed=seed,
        )
        self.name = f"simulated_heavy_hex_d{distance}"

    @property
    def target(self):
        return self._generic.target

    def configuration(self):
        return SimpleNamespace(simulator=False)

    def properties(self):
        return _SimulatedProperties(self._generic.target)


class _SimulatedService:
    def __init__(self, backend):
        self._backend = backend

    def backends(self):
        return [self._backend]


class SimulatedIBMBackend(IBMBackend):
    def __init__(self, provider_backend: SimulatedProviderBackend | None = None):
        super().__init__()
        self._provider_backend = provider_backend or SimulatedProviderBackend()

    def connect(self, backend_name: str | None = None) -> None:
        if backend_name not in (None, self._provider_backend.name):
            raise BackendConnectionError(f"unknown simulated backend {backend_name!r}")
        self._service = _SimulatedService(self._provider_backend)
        self._backend = self._provider_backend
