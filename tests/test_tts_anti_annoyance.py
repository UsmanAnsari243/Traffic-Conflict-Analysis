"""Tests for anti-annoyance TTS FSM: persistence, cooldowns, steady-state suppression, global gap, TTL, preemption."""
from __future__ import annotations

from traffic_conflict.pipeline.tts_scheduler import TTSScheduler


def _alert(
    tid: int = 1,
    severity: str = "caution",
    zone: str = "front",
    cls: str = "car",
    distance_m: float = 20.0,
    ttc_ego_s: float = 3.2,
    conf: float = 0.85,
    rec_kmh: float | None = 35.0,
) -> dict:
    return {
        "track_id": tid,
        "severity": severity,
        "zone": zone,
        "cls": cls,
        "cls_spoken": cls,
        "distance_m": distance_m,
        "ttc_ego_s": ttc_ego_s,
        "confidence": conf,
        "recommended_speed_kmh": rec_kmh,
        "parked_static": False,
    }


def test_persistence_gate_and_immediate_high_conf_critical():
    tts = TTSScheduler(preset="Balanced", enabled=True)

    # 1-2 frames of caution must NOT speak (min_persist_frames = 3)
    assert tts.step(0.0, [_alert(tid=1, severity="caution")]) == []
    assert tts.step(0.1, [_alert(tid=1, severity="caution")]) == []

    # 3rd consecutive frame speaks
    ev3 = tts.step(0.2, [_alert(tid=1, severity="caution")])
    assert len(ev3) == 1
    assert ev3[0]["severity"] == "caution"
    assert set(ev3[0].keys()) >= {
        "event_id",
        "priority",
        "severity",
        "zone",
        "cls",
        "distance_m",
        "recommended_speed_kmh",
        "text",
        "timestamp_s",
        "preempts_active",
        "reason",
    }

    # High-conf critical (>= 0.55) speaks immediately on first frame
    ev_crit = tts.step(0.5, [_alert(tid=2, severity="critical", conf=0.80, distance_m=5.0, ttc_ego_s=0.9, rec_kmh=0.0)])
    assert len(ev_crit) == 1
    assert ev_crit[0]["severity"] == "critical"


def test_steady_state_suppression_per_severity_cooldown_and_presets():
    tts = TTSScheduler(preset="Balanced", enabled=True)
    # Trigger caution after 3 frames at t=0.2
    for i in range(3):
        out = tts.step(i * 0.1, [_alert(tid=1, severity="caution", distance_m=22.0, ttc_ego_s=3.5)])
    assert len(out) == 1
    assert tts.spoken_count == 1

    # Repeated steady-state caution inside 10.0s cooldown is suppressed
    for step_i in range(1, 20):
        t = 0.2 + step_i * 0.4  # up to t=7.8s (< 10.0s)
        assert tts.step(t, [_alert(tid=1, severity="caution", distance_m=21.5, ttc_ego_s=3.4)]) == []
    assert tts.suppressed_count >= 15
    assert tts.spoken_count == 1

    # Tracker ID flicker (1 -> 99) in same (zone, cls) still honors fallback cooldown
    assert tts.step(8.2, [_alert(tid=99, severity="caution", distance_m=21.5, ttc_ego_s=3.4)]) == []

    # After 10.0s cooldown expires, steady-state hazard may remind once per cooldown window
    rem = []
    for t_rem in (10.3, 10.4, 10.5):
        rem = tts.step(t_rem, [_alert(tid=1, severity="caution", distance_m=21.5, ttc_ego_s=3.4)])
    assert len(rem) == 1
    assert rem[0]["reason"] == "cooldown_reminder"

    # Alert-Only suppresses caution completely
    tts_ao = TTSScheduler(preset="Alert-Only", enabled=True)
    for i in range(5):
        assert tts_ao.step(i * 0.1, [_alert(tid=5, severity="caution")]) == []
    assert tts_ao.spoken_count == 0
    assert tts_ao.suppressed_count == 5


def test_escalation_breaks_cooldown_and_global_min_gap():
    tts = TTSScheduler(preset="Balanced", enabled=True)
    # Speak caution at t=0.2 (distance 20m, ttc 3.5s)
    for i in range(3):
        tts.step(i * 0.1, [_alert(tid=1, severity="caution", distance_m=20.0, ttc_ego_s=3.5)])
    assert tts.spoken_count == 1

    # Another distinct non-critical hazard within global_min_gap_s=2.0s is held back
    for i in range(3):
        out_other = tts.step(0.5 + i * 0.1, [_alert(tid=2, severity="urgent", zone="left-front", cls="person", distance_m=15.0, ttc_ego_s=2.6)])
    assert out_other == []

    # Once >= 2.0s has elapsed, persisted urgent alert speaks
    out_after_gap = []
    for t_g in (2.0, 2.1, 2.3):
        out_after_gap = tts.step(t_g, [_alert(tid=2, severity="urgent", zone="left-front", cls="person", distance_m=15.0, ttc_ego_s=2.6)])
    assert len(out_after_gap) == 1

    # Gap shrinks >= 35% (20m -> 12m) on track 1 breaks through 10s caution cooldown immediately
    tts_esc = TTSScheduler(preset="Balanced", enabled=True)
    for i in range(3):
        tts_esc.step(i * 0.1, [_alert(tid=1, severity="caution", distance_m=20.0, ttc_ego_s=3.5)])
    assert tts_esc.spoken_count == 1
    ev_esc = tts_esc.step(2.5, [_alert(tid=1, severity="caution", distance_m=12.0, ttc_ego_s=1.4)])
    assert len(ev_esc) == 1
    assert ev_esc[0]["reason"] in ("ttc_escalation", "gap_shrink_escalation")


def test_bounded_queue_ttl_drop_and_severity_preemption():
    tts = TTSScheduler(preset="Balanced", enabled=True)

    # Enqueue 2 lower-priority items (queue maxlen = 2)
    tts.enqueue(_alert(tid=1, severity="caution", zone="left-front"), timestamp_s=1.0, bypass_gates=True)
    tts.enqueue(_alert(tid=2, severity="urgent", zone="right-front"), timestamp_s=1.1, bypass_gates=True)
    assert tts.queue_depth == 2

    # Critical alert preempts lower-severity queued utterances
    crit = tts.enqueue(_alert(tid=3, severity="critical", zone="front", distance_m=4.0, rec_kmh=0.0), timestamp_s=1.2, bypass_gates=True)
    assert crit is not None
    assert crit["preempts_active"] is True
    assert tts.preempted_count >= 1
    popped = tts.pop_next(1.2)
    assert popped is not None and popped["severity"] == "critical"

    # TTL drop test: enqueue caution at t=5.0, check pop_next at t=6.8 (> ttl_s=1.5s) -> dropped
    tts2 = TTSScheduler(preset="Balanced", enabled=True)
    tts2.enqueue(_alert(tid=10, severity="caution", zone="front"), timestamp_s=5.0, bypass_gates=True)
    assert tts2.queue_depth == 1
    assert tts2.pop_next(6.8) is None
    assert tts2.dropped_ttl_count == 1
    assert tts2.queue_depth == 0


def test_spoken_by_key_pruned_over_long_stream():
    tts = TTSScheduler(preset="Balanced", enabled=True)
    for i in range(60):
        t = i * 3.0  # spans 0s .. 177s (> 2.5s critical cooldown so every track speaks)
        ev = tts.step(t, [_alert(tid=1000 + i, severity="critical", conf=0.9, distance_m=4.0, ttc_ego_s=0.8)])
        assert len(ev) == 1
    # Balanced max active cooldown = 10s -> stale_after_s = 60s -> at most ~21 keys in last 60s
    assert len(tts._spoken_by_key) <= 22
    assert (1000, "car", "front") not in tts._spoken_by_key
    assert (1059, "car", "front") in tts._spoken_by_key

    # Alert-Only has a 999999s sentinel for suppressed caution; urgent/critical entries must still prune at 60s
    tts_ao = TTSScheduler(preset="Alert-Only", enabled=True)
    for i in range(50):
        t = i * 3.0  # spans 0s .. 147s
        ev_ao = tts_ao.step(t, [_alert(tid=2000 + i, severity="critical", conf=0.9, distance_m=4.0, ttc_ego_s=0.8)])
        assert len(ev_ao) == 1
    assert len(tts_ao._spoken_by_key) <= 22
    assert (2000, "car", "front") not in tts_ao._spoken_by_key
    assert (2049, "car", "front") in tts_ao._spoken_by_key


def test_config_overrides_in_init_and_precedence():
    tts_cfg = TTSScheduler(
        config={
            "min_persist_frames": 5,
            "global_min_gap_s": 4.5,
            "cooldowns_s": {"caution": 15.0, "urgent": 7.0},
        }
    )
    assert tts_cfg.min_persist_frames == 5
    assert tts_cfg.global_min_gap_s == 4.5
    assert tts_cfg._cooldowns["caution"] == 15.0
    assert tts_cfg._cooldowns["urgent"] == 7.0

    # Explicit preset overrides config defaults
    tts_preset = TTSScheduler(
        preset="Alert-Only",
        config={"min_persist_frames": 5, "global_min_gap_s": 4.5, "cooldowns_s": {"urgent": 9.0}},
    )
    assert tts_preset.preset == "Alert-Only"
    assert tts_preset.min_persist_frames == 3
    assert tts_preset.global_min_gap_s == 2.5
    assert tts_preset._cooldowns["urgent"] == 6.0

    # Explicit cooldown_override_s overrides config cooldowns_s
    tts_ov = TTSScheduler(
        cooldown_override_s=12.0,
        config={"min_persist_frames": 4, "cooldowns_s": {"caution": 20.0}},
    )
    assert tts_ov.min_persist_frames == 4
    assert tts_ov._cooldowns["caution"] == 12.0
    assert tts_ov._cooldowns["urgent"] == 6.0
