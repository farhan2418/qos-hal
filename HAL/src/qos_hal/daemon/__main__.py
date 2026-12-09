"""
Daemon entry point. Builds the one shared Backend instance for the
daemon's lifetime, wires it into a dispatcher, and starts the Unix
socket server.

Run directly for local testing:  python -m qos_hal.daemon
(systemd unit wiring comes later — see project roadmap.)
"""

import logging
import os
import sys

import qos_hal.ibm  # noqa: F401 — import registers "ibm" with the registry
from qos_hal.cached_backend import (
    DEFAULT_CALIBRATION_TTL_SECONDS,
    DEFAULT_TOPOLOGY_TTL_SECONDS,
    CachedBackend,
)
from qos_hal.daemon.dispatch import make_dispatcher
from qos_hal.daemon.server import DaemonServer
from qos_hal.registry import get_backend

DEFAULT_SOCKET_PATH = "/tmp/qos_hal.sock"

# Optional cache-TTL overrides. Setting QOS_CALIBRATION_TTL_SECONDS=0 makes
# every get_calibration() hit the provider (CachedBackend treats a TTL of 0
# as "never fresh"), which is what experiments that need calibration data
# from the same moment as a direct provider read require.
QOS_TOPOLOGY_TTL_ENV = "QOS_TOPOLOGY_TTL_SECONDS"
QOS_CALIBRATION_TTL_ENV = "QOS_CALIBRATION_TTL_SECONDS"


def ttl_from_env(name: str, default: float) -> float:
    """Read a non-negative TTL (seconds) from the environment.

    Unset or empty -> default. An invalid or negative value raises at
    startup rather than silently falling back, so a typo in a service
    unit can't quietly leave the cache on the wrong policy.
    """
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number of seconds, got {raw!r}") from None
    if value < 0 or value != value:  # negative or NaN
        raise ValueError(f"{name} must be >= 0, got {raw!r}")
    return value


def main(socket_path: str = DEFAULT_SOCKET_PATH) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    # One shared Backend for the daemon's whole lifetime — every client
    # request is dispatched against this same instance (see design notes
    # in server.py / dispatch.py).
    backend = CachedBackend(
        get_backend("ibm"),
        topology_ttl_seconds=ttl_from_env(QOS_TOPOLOGY_TTL_ENV, DEFAULT_TOPOLOGY_TTL_SECONDS),
        calibration_ttl_seconds=ttl_from_env(QOS_CALIBRATION_TTL_ENV, DEFAULT_CALIBRATION_TTL_SECONDS),
    )
    dispatcher = make_dispatcher(backend)
    server = DaemonServer(socket_path, dispatcher)

    server.serve_forever()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SOCKET_PATH)
