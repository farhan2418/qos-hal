"""Tests for the daemon's environment-driven cache TTL configuration."""

import math

import pytest

from qos_hal.cached_backend import CachedBackend
from qos_hal.daemon.__main__ import ttl_from_env
from tests.daemon_helpers import FakeBackend


def test_unset_returns_default(monkeypatch):
    monkeypatch.delenv("QOS_TEST_TTL", raising=False)
    assert ttl_from_env("QOS_TEST_TTL", 300.0) == 300.0


def test_empty_returns_default(monkeypatch):
    monkeypatch.setenv("QOS_TEST_TTL", "  ")
    assert ttl_from_env("QOS_TEST_TTL", 300.0) == 300.0


def test_valid_value_is_parsed(monkeypatch):
    monkeypatch.setenv("QOS_TEST_TTL", "12.5")
    assert ttl_from_env("QOS_TEST_TTL", 300.0) == 12.5


def test_zero_is_allowed(monkeypatch):
    monkeypatch.setenv("QOS_TEST_TTL", "0")
    assert ttl_from_env("QOS_TEST_TTL", 300.0) == 0.0


@pytest.mark.parametrize("bad", ["abc", "-1", "nan"])
def test_invalid_values_fail_loudly(monkeypatch, bad):
    monkeypatch.setenv("QOS_TEST_TTL", bad)
    with pytest.raises(ValueError, match="QOS_TEST_TTL"):
        ttl_from_env("QOS_TEST_TTL", 300.0)


def test_zero_calibration_ttl_refetches_every_call():
    """TTL 0 must mean 'never fresh' -- the property the experiments rely on."""

    class Counting(FakeBackend):
        calls = 0

        def get_calibration(self):
            type(self).calls += 1
            return super().get_calibration()

    cached = CachedBackend(Counting(), calibration_ttl_seconds=0.0)
    cached.get_calibration()
    cached.get_calibration()
    cached.get_calibration()
    assert Counting.calls == 3
