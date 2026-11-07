"""Tests for Versioned Hardware Profiles and 4-Tier Joint Envelopes."""

from __future__ import annotations

import pytest

from app.joints import (
    CONTROLLABLE_INDICES,
    get_active_profile,
    resolve,
    set_active_profile,
)
from app.profiles import HardwareProfile, get_default_profile, get_registry


def test_registry_loads_checked_in_profiles():
    reg = get_registry()
    profiles = reg.list_profiles()
    assert len(profiles) >= 3
    profile_ids = [p["profile_id"] for p in profiles]
    assert "bittle-standard-biboard-v1-p1s" in profile_ids
    assert "bittle-standard-nyboard-v1-p1s" in profile_ids
    assert "bittle-tail-installed-nyboard-v1-p1s" in profile_ids


def test_standard_profile_has_nine_joints_excluding_tail():
    p = get_registry().get("bittle-standard-biboard-v1-p1s")
    assert len(p.installed_joints) == 9
    assert 0 in p.installed_joints
    assert 1 not in p.installed_joints  # Tail must NOT be installed on standard Bittle
    for leg_joint in range(8, 16):
        assert leg_joint in p.installed_joints


def test_tail_installed_profile_has_ten_joints():
    p = get_registry().get("bittle-tail-installed-nyboard-v1-p1s")
    assert len(p.installed_joints) == 10
    assert 1 in p.installed_joints


def test_four_tier_envelopes():
    p = get_registry().get("bittle-standard-biboard-v1-p1s")
    env_head = p.get_envelope(0)
    assert env_head.firmware_min == -120
    assert env_head.firmware_max == 120
    assert env_head.tested_min == -90
    assert env_head.tested_max == 90
    assert env_head.agent_min == -60
    assert env_head.agent_max == 60

    env_knee = p.get_envelope(12)
    assert env_knee.firmware_min == -80
    assert env_knee.firmware_max == 200
    assert env_knee.agent_min == 30
    assert env_knee.agent_max == 95


def test_profile_hash_is_deterministic():
    p1 = get_registry().get("bittle-standard-biboard-v1-p1s")
    h1 = p1.profile_hash()
    h2 = p1.profile_hash()
    assert len(h1) == 64
    assert h1 == h2


def test_tail_installed_profile_narrows_the_tail_envelope():
    """The tail servo is installed, but the physical tail arm narrows every tier (TCK-1011).

    Raw firmware accepts -85..85 on joint 1; the tested clearance is tighter and the
    agent envelope tighter still, so the validator can never drive the tail into the shell.
    """
    p = get_registry().get("bittle-tail-installed-nyboard-v1-p1s")
    env = p.get_envelope(1)
    assert (env.firmware_min, env.firmware_max) == (-85, 85)
    assert env.tested_min > env.firmware_min and env.tested_max < env.firmware_max
    assert (env.tested_min, env.tested_max) == (-60, 60)
    assert env.agent_min > env.tested_min and env.agent_max < env.tested_max
    assert (env.agent_min, env.agent_max) == (-45, 45)

    try:
        set_active_profile("bittle-tail-installed-nyboard-v1-p1s")
        tail = resolve(1)
        assert tail.used is True
        assert (tail.tested_min, tail.tested_max) == (-60, 60)
        assert (tail.agent_min, tail.agent_max) == (-45, 45)
        # The wire tier is bounded by firmware (-85..85), so all four tiers nest:
        # agent ⊂ tested ⊂ firmware == transport here.
        assert (tail.safe_min, tail.safe_max) == (-85, 85)
        assert tail.tested_min > tail.safe_min and tail.tested_max < tail.safe_max
        assert tail.agent_min > tail.tested_min and tail.agent_max < tail.tested_max
        assert tail.wire_clipped is False
    finally:
        set_active_profile("bittle-standard-biboard-v1-p1s")


def test_profile_rate_limits_override_the_global_default():
    """A profile may pin its own servo duty cycle; others fall back to the settings (TCK-1008)."""
    from dataclasses import replace

    from app.safety import SafetyValidator

    base = get_registry().get("bittle-standard-biboard-v1-p1s")
    assert base.rate_per_sec is None and base.rate_burst is None

    validator = SafetyValidator(rate_per_sec=8.0, burst=16, profile=base)
    assert (validator._limiter.rate, validator._limiter.burst) == (8.0, 16)
    assert validator.status()["rate_limit"]["rate_per_sec"] == 8.0

    tuned = replace(base, rate_per_sec=2.5, rate_burst=5)
    validator.set_profile(tuned)
    assert validator.profile is tuned
    assert (validator._limiter.rate, validator._limiter.burst) == (2.5, 5)

    validator.set_profile(base)
    assert (validator._limiter.rate, validator._limiter.burst) == (8.0, 16)


def test_profile_with_custom_limits_retunes_the_controller_on_switch():
    from dataclasses import replace

    from app.config import Settings
    from app.controller import Controller

    base = get_registry().get("bittle-standard-biboard-v1-p1s")
    tuned = replace(base, rate_per_sec=3.0, rate_burst=6)
    ctrl = Controller(Settings(allow_real_hardware=False))
    try:
        ctrl.set_profile(tuned)
        assert ctrl.safety.profile is tuned
        assert (ctrl.safety._limiter.rate, ctrl.safety._limiter.burst) == (3.0, 6)
    finally:
        ctrl.set_profile(base)
        assert ctrl.safety._limiter.rate == ctrl.settings.rate_per_sec
        assert ctrl.safety._limiter.burst == ctrl.settings.rate_burst

    try:
        # Switch to tail profile
        set_active_profile("bittle-tail-installed-nyboard-v1-p1s")
        assert resolve(1).used is True
        from app.joints import get_controllable_indices
        assert 1 in get_controllable_indices()
    finally:
        # Always switch back to standard profile so subsequent tests are clean
        set_active_profile("bittle-standard-biboard-v1-p1s")

    from app.joints import get_controllable_indices
    assert resolve(1).used is False
    assert 1 not in get_controllable_indices()
