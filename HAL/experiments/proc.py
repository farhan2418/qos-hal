import os, socket, subprocess, sys, time


def wait_ready(path, timeout=20):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        s = socket.socket(socket.AF_UNIX)
        try:
            s.connect(path)
            return
        except OSError:
            time.sleep(0.02)
        finally:
            s.close()
    raise TimeoutError(path)


def start_daemon(sock, **env):
    e = {**os.environ, **{k: str(v) for k, v in env.items()}}
    p = subprocess.Popen([sys.executable, "-m", "experiments.fault_daemon", sock], env=e,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wait_ready(sock)
    return p


def kill(p):
    p.kill()
    p.wait()
