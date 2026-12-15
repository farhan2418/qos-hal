"""T2 (sandbox half): cost of the daemon path versus calling the backend in-process.

The daemon runs as a separate process. 'direct' is the same backend method called in
this process, so overhead = socket + JSON + serialization + dataclass decode + thread hop.
Provider network latency is NOT included (needs hardware); see the README for that half.
"""
import json, os, statistics as st, tempfile, time
from dataclasses import asdict

from experiments.circuits import ghz
from experiments.proc import kill, start_daemon
from experiments.simulated import SimulatedIBMBackend, SimulatedProviderBackend
from qos_hal.client import QosHalClient, _encode_circuit
from qos_hal.target_builder import build_target
from tests.daemon_helpers import FakeBackend

N, WARM = 300, 20


def bench(fn):
    for _ in range(WARM):
        fn()
    t = []
    for _ in range(N):
        a = time.perf_counter(); fn(); t.append((time.perf_counter() - a) * 1e3)
    t.sort()
    return st.median(t), t[int(0.95 * N) - 1]


def main():
    d = tempfile.mkdtemp(prefix="t2_")
    s_unc, s_hit, s_fake = (os.path.join(d, n) for n in ("unc.sock", "hit.sock", "fake.sock"))
    procs = [start_daemon(s_unc, BACKEND="sim", CAL_TTL=0), start_daemon(s_hit, BACKEND="sim", CAL_TTL=3600),
             start_daemon(s_fake, BACKEND="fake")]
    try:
        direct = SimulatedIBMBackend(SimulatedProviderBackend(distance=9)); direct.connect()
        fake = FakeBackend()
        qc = ghz(20); qpy_b64 = len(_encode_circuit(qc))
        topo_b = len(json.dumps(asdict(direct.get_topology()), default=str))
        cal_b = len(json.dumps(asdict(direct.get_calibration()), default=str))
        c_unc, c_hit, c_fake = QosHalClient(s_unc), QosHalClient(s_hit), QosHalClient(s_fake)
        for c in (c_unc, c_hit, c_fake):
            c.connect()
        c_unc.connect_backend(); c_hit.connect_backend()
        nq = direct.get_topology().num_qubits
        rows = [
            ("list_available_backends (tiny payload)", fake.list_available_backends, c_fake.list_available_backends, "fake"),
            ("get_job_status", lambda: fake.get_job_status("FAKE_x"), lambda: c_fake.get_job_status("FAKE_x"), "fake"),
            ("get_result", lambda: fake.get_result("FAKE_x"), lambda: c_fake.get_result("FAKE_x"), "fake"),
            (f"submit_job ({qpy_b64} B QPY, 20 qubits)", lambda: fake.submit_job(qc), lambda: c_fake.submit_job(qc), "fake"),
            (f"get_topology ({topo_b} B, {nq} qubits), no cache", direct.get_topology, c_unc.get_topology, "sim"),
            (f"get_calibration ({cal_b} B), no cache", direct.get_calibration, c_unc.get_calibration, "sim"),
            ("get_topology, daemon cache hit", direct.get_topology, c_hit.get_topology, "sim"),
            ("get_calibration, daemon cache hit", direct.get_calibration, c_hit.get_calibration, "sim"),
            ("get_target (2 RPCs + build_target), no cache",
             lambda: build_target(direct.get_topology(), direct.get_calibration()), c_unc.get_target, "sim"),
        ]
        out = []
        print(f"{'operation':<52}{'direct ms':>10}{'daemon ms':>10}{'p95 ms':>8}{'overhead':>10}")
        for name, f_direct, f_daemon, _ in rows:
            dm, _ = bench(f_direct); cm, cp95 = bench(f_daemon)
            out.append({"operation": name, "direct_median_ms": dm, "daemon_median_ms": cm, "daemon_p95_ms": cp95, "overhead_ms": cm - dm})
            print(f"{name:<52}{dm:>10.3f}{cm:>10.3f}{cp95:>8.2f}{cm - dm:>10.3f}")
        os.makedirs("experiments/results/t2", exist_ok=True)
        json.dump({"n": N, "num_qubits": nq, "topology_bytes": topo_b, "calibration_bytes": cal_b, "rows": out},
                  open("experiments/results/t2/results.json", "w"), indent=2)
    finally:
        for p in procs:
            kill(p)


if __name__ == "__main__":
    main()
