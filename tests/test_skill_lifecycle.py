"""Tests for Skill Promotion Lifecycle and Gate Enforcement."""

from __future__ import annotations

import pytest

from app.motion.lifecycle import LifecycleError, SkillLifecycleManager
from app.motion.schema import SkillFrame, SkillIR


@pytest.fixture
def lifecycle():
    return SkillLifecycleManager()


@pytest.fixture
def sample_ir():
    return SkillIR(
        name="test_lifecyle_skill",
        profile_id="bittle-standard-biboard-v1-p1s",
        frames=[
            SkillFrame(angles_deg={0: 10}, speed_deg_per_step=4, delay_ms=50),
            SkillFrame(angles_deg={0: 0}, speed_deg_per_step=4, delay_ms=50),
        ],
    )


def test_lifecycle_full_promotion_pipeline(lifecycle, sample_ir):
    # 1. Validate & Compile
    val_res, manifest = lifecycle.validate_and_compile(sample_ir)
    assert val_res.valid is True
    assert manifest is not None
    m_hash = manifest.payload_hash
    assert manifest.status == "validated"

    # Cannot promote directly from validated without simulation and approval
    with pytest.raises(LifecycleError):
        lifecycle.promote(m_hash)

    # 2. Record Simulation
    manifest = lifecycle.record_simulation(m_hash, {"sim_fk": "pass"})
    assert manifest.status == "simulated"
    assert manifest.simulated is True

    # 3. Record Canary
    manifest = lifecycle.record_canary(m_hash, "Ran on stand with feet suspended; smooth motion")
    assert manifest.status == "canaried"

    # 4. Human Approval
    manifest = lifecycle.approve(m_hash, approver="operator_human")
    assert manifest.status == "approved"
    assert manifest.approved_by == "operator_human"

    # 5. Promotion
    assert not lifecycle.is_callable_on_real(m_hash)
    manifest = lifecycle.promote(m_hash)
    assert manifest.status == "promoted"
    assert manifest.promoted is True
    assert lifecycle.is_callable_on_real(m_hash)

    # 6. Revocation
    manifest = lifecycle.revoke(m_hash, reason="re-tested with new battery")
    assert manifest.status == "revoked"
    assert not lifecycle.is_callable_on_real(m_hash)


def test_run_approved_skill_collects_frame_adjustments(monkeypatch):
    """A manifest compiled against a WIDER profile still runs, but every frame the wire
    range pulled in must be reported -- not silently dropped (TCK-1005)."""
    import asyncio
    from types import SimpleNamespace

    import app.controller as controller_mod
    from app.config import Settings
    from app.controller import Controller

    frames = [
        SimpleNamespace(angles_deg={12: 200}, delay_ms=0),
        SimpleNamespace(angles_deg={12: 199}, delay_ms=0),
    ]
    manifest = SimpleNamespace(ir=SimpleNamespace(name="legacy_wide_profile", frames=frames))
    fake_lifecycle = SimpleNamespace(
        get_manifest=lambda h: manifest,
        is_callable_on_real=lambda h: True,
    )
    monkeypatch.setattr(controller_mod, "get_lifecycle", lambda: fake_lifecycle)

    ctrl = Controller(Settings(allow_real_hardware=False))
    ctrl.safety._limiter._tokens = float(ctrl.safety._limiter.burst)
    result, got, adjustments = asyncio.run(ctrl.run_approved_skill("deadbeef", target="sim"))

    assert got is manifest and result.ok
    assert [a.frame for a in adjustments] == [0, 1]
    assert [a.joint_index for a in adjustments] == [12, 12]
    assert [a.requested for a in adjustments] == [200, 199]
    assert [a.applied for a in adjustments] == [127, 127]
    assert {a.reason for a in adjustments} == {"wire_range"}
