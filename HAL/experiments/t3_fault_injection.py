"""T3: fault injection against the real daemon (subprocess) and real client.

A relay between client and daemon severs connections at exact points (before the
daemon sees a request, or after it executed but before the reply). Daemon crashes
are real SIGKILLs. Daemon-side effects are counted from a log file, so duplicate
submissions are observed, not inferred.
"""
import argparse, json, os, socket, statistics as st, tempfile, threading, time

import qos_hal.client as client_mod
from experiments.circuits import ghz
from experiments.proc import kill, start_daemon, wait_ready
from qos_hal.client import QosHalClient, QosHalClientError


class Proxy:
    """Line-oriented relay with one-shot faults: drop_request, drop_reply, delay_reply."""

    def __init__(self, path, upstream):
        self.path, self.upstream, self.pending, self.lock = path, upstream, None, threading.Lock()
        self.srv = socket.socket(socket.AF_UNIX); self.srv.bind(path); self.srv.listen()
        threading.Thread(target=self._accept, daemon=True).start()

    def arm(self, mode, delay=0.0):
        with self.lock:
            self.pending = (mode, delay)

    def _take(self):
        with self.lock:
            f, self.pending = self.pending, None
            return f

    def _accept(self):
        while True:
            try:
                c, _ = self.srv.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(c,), daemon=True).start()

    def _serve(self, c):
        up = socket.socket(socket.AF_UNIX)
        try:
            up.connect(self.upstream)
            cf, uf = c.makefile("rb"), up.makefile("rb")
            while True:
                line = cf.readline()
                if not line:
                    break
                fault = self._take()
                mode, delay = fault if fault else (None, 0)
                if mode == "drop_request":
                    break
                up.sendall(line)
                reply = uf.readline()
                if not reply or mode == "drop_reply":
                    break
                if mode == "delay_reply":
                    time.sleep(delay)
                c.sendall(reply)
        except OSError:
            pass
        finally:
            c.close(); up.close()


def count(log, kind):
    return open(log).read().split().count(kind) if os.path.exists(log) else 0


def run(n):
    d = tempfile.mkdtemp(prefix="t3_")
    dsock, psock, log = (os.path.join(d, x) for x in ("d.sock", "p.sock", "log"))
    qc = ghz(5)
    res = {}
    daemon = start_daemon(dsock, BACKEND="fake", FAULT_LOG=log)
    proxy = Proxy(psock, dsock)

    def trial(arm=None, delay=0.0, **kw):
        c = QosHalClient(psock, **kw); c.connect()
        return c

    # A/B/C: faults on read / session calls
    for name, mode, call in (("A read: request lost", "drop_request", lambda c: c.get_topology()),
                             ("B read: reply lost", "drop_reply", lambda c: c.get_topology()),
                             ("C session: reply lost", "drop_reply", lambda c: c.connect_backend())):
        ok, lat, execs = 0, [], 0
        for _ in range(n):
            c = trial(); before = count(log, "connect")
            proxy.arm(mode); t = time.perf_counter()
            try:
                call(c); ok += 1; lat.append((time.perf_counter() - t) * 1e3)
            except QosHalClientError:
                pass
            execs += count(log, "connect") - before; c.close()
        res[name] = {"trials": n, "succeeded": ok, "median_ms": round(st.median(lat), 2) if lat else None,
                     "daemon_executions_per_call": execs / n if name.startswith("C") else None}

    # D/E: faults on a write call, with the shipped policy and with naive retry-everything
    for name, mode, naive in (("D write: request lost", "drop_request", False), ("E write: reply lost", "drop_reply", False),
                              ("E' write: reply lost, naive retry-all", "drop_reply", True)):
        saved = client_mod._RETRY_TIERS
        if naive:
            client_mod._RETRY_TIERS = frozenset({"session", "read", "write"})
        err_guidance = raised = recovered = 0; submitted = 0
        try:
            for _ in range(n):
                c = trial(); before = count(log, "submit")
                proxy.arm(mode)
                try:
                    c.submit_job(qc)
                except QosHalClientError as e:
                    raised += 1; err_guidance += ("get_job_status" in str(e) or "no job_id" in str(e))
                    try:
                        c.list_available_backends(); recovered += 1
                    except QosHalClientError:
                        pass
                submitted += count(log, "submit") - before; c.close()
        finally:
            client_mod._RETRY_TIERS = saved
        res[name] = {"trials": n, "error_raised": raised, "error_has_guidance": err_guidance,
                     "client_usable_next_call": recovered, "jobs_reaching_backend": submitted,
                     "duplicate_submissions": max(0, submitted - n)}

    # F: slow reply beyond the read timeout
    t_err, not_conn, healed, lazily = [], 0, 0, 0
    for _ in range(min(n, 20)):
        c = trial(read_timeout=0.2); proxy.arm("delay_reply", 1.0); t = time.perf_counter()
        try:
            c.get_topology()
        except QosHalClientError as e:
            t_err.append((time.perf_counter() - t) * 1e3)
        try:
            c.get_topology(); lazily += 1
        except QosHalClientError as e:
            not_conn += "not connected" in str(e)
            c.connect()
            try:
                c.get_topology(); healed += 1
            except QosHalClientError:
                pass
        c.close()
    res["F timeout (reply 1.0 s, read timeout 0.2 s)"] = {"trials": len(t_err), "median_error_ms": round(st.median(t_err), 1),
        "next_call_succeeds_without_connect": lazily, "next_call_says_not_connected": not_conn, "works_after_manual_connect": healed}

    # H: malformed input straight to the daemon
    payloads = [b"not json\n", b"{}\n", b'{"method":"nope","params":{}}\n', b"\xff\xfe\x00\n", b'{"method":"get_topology","params":{"x":1}\n',
                b'[1,2,3]\n', b'{"method": 5}\n', b'{"method":"get_job_status","params":{}}\n']
    typed = alive = 0
    for p in payloads:
        s = socket.socket(socket.AF_UNIX); s.settimeout(3); s.connect(dsock); s.sendall(p)
        try:
            r = json.loads(s.makefile("rb").readline() or b"null"); typed += bool(r and r.get("ok") is False)
        except Exception:
            pass
        s.close()
        c = QosHalClient(dsock); c.connect()
        try:
            c.list_available_backends(); alive += 1
        except QosHalClientError:
            pass
        c.close()
    res["H malformed requests to the daemon"] = {"payloads": len(payloads), "typed_error_replies": typed, "daemon_still_serving": alive}
    kill(daemon)

    # G: real daemon crash and restart during a polling loop
    g = {}
    for policy in ("no handling", "caller reconnects on error"):
        rows = []
        for _ in range(min(n, 4)):
            p = start_daemon(dsock, BACKEND="fake", FAULT_LOG=log)
            c = QosHalClient(dsock); c.connect()
            ev, stop = [], threading.Event()

            def poll():
                while not stop.is_set():
                    t = time.monotonic()
                    try:
                        c.get_job_status("FAKE_x"); ev.append((t, True))
                    except QosHalClientError:
                        ev.append((t, False))
                        if policy != "no handling":
                            try:
                                c.connect()
                            except QosHalClientError:
                                pass
                    time.sleep(0.02)

            th = threading.Thread(target=poll); th.start(); time.sleep(0.7)
            t_kill = time.monotonic(); kill(p)
            p = start_daemon(dsock, BACKEND="fake", FAULT_LOG=log); t_up = time.monotonic()
            time.sleep(3.0); stop.set(); th.join(); c.close(); kill(p)
            after = [e for e in ev if e[0] >= t_up]
            first_ok = next((t for t, ok in after if ok), None)
            rows.append({"restart_s": t_up - t_kill, "failed_polls": sum(1 for t, ok in ev if not ok),
                         "ok_polls_after_restart": sum(1 for t, ok in after if ok),
                         "recovery_s": None if first_ok is None else first_ok - t_up})
        rec = [r["recovery_s"] for r in rows if r["recovery_s"] is not None]
        g[policy] = {"trials": len(rows), "median_restart_s": round(st.median(r["restart_s"] for r in rows), 2),
                     "recovered": len(rec), "median_recovery_s": round(st.median(rec), 2) if rec else None,
                     "median_failed_polls": st.median(r["failed_polls"] for r in rows)}
    res["G daemon killed (SIGKILL) and restarted during polling"] = g
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=50)
    r = run(ap.parse_args().n)
    os.makedirs("experiments/results/t3", exist_ok=True)
    json.dump(r, open("experiments/results/t3/results.json", "w"), indent=2)
    for k, v in r.items():
        print(f"{k}\n   {json.dumps(v)}")
