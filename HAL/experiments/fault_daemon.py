"""Daemon subprocess for T2/T3. BACKEND=fake logs submit/connect to FAULT_LOG; BACKEND=sim serves a simulated IBM device."""
import os, sys
from qos_hal.cached_backend import CachedBackend
from qos_hal.daemon.dispatch import make_dispatcher
from qos_hal.daemon.server import DaemonServer


def build():
    if os.environ.get("BACKEND", "fake") == "sim":
        from experiments.simulated import SimulatedIBMBackend, SimulatedProviderBackend
        b = SimulatedIBMBackend(SimulatedProviderBackend(distance=int(os.environ.get("DISTANCE", "9"))))
        ttl = float(os.environ.get("CAL_TTL", "0"))
        return CachedBackend(b, topology_ttl_seconds=ttl, calibration_ttl_seconds=ttl)
    from tests.daemon_helpers import FakeBackend
    log = os.environ.get("FAULT_LOG")

    class Logged(FakeBackend):
        def _w(self, s):
            if log:
                with open(log, "a") as f:
                    f.write(s + "\n")

        def submit_job(self, c):
            self._w("submit")
            return super().submit_job(c)

        def connect(self, name=None):
            self._w("connect")
            return super().connect(name)

    return Logged()


if __name__ == "__main__":
    DaemonServer(sys.argv[1], make_dispatcher(build())).serve_forever()
