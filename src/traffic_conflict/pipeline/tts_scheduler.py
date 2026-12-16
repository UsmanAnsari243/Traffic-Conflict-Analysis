"""Anti-annoyance TTS scheduler FSM with persistence, cooldowns, steady-state suppression, and preemption."""
from __future__ import annotations

import math
import threading
import uuid
from collections import deque
from typing import Any

from ..utils.config import get

SEVERITY_PRIORITY: dict[str, int] = {
    "clear": 0,
    "caution": 1,
    "urgent": 2,
    "critical": 3,
}

PRESET_DEFAULTS: dict[str, dict[str, Any]] = {
    "Conservative": {
        "min_persist_frames": 2,
        "global_min_gap_s": 1.5,
        "suppress_caution": False,
        "cooldowns_s": {"caution": 6.0, "urgent": 3.5, "critical": 2.0},
    },
    "Balanced": {
        "min_persist_frames": 3,
        "global_min_gap_s": 2.0,
        "suppress_caution": False,
        "cooldowns_s": {"caution": 10.0, "urgent": 5.0, "critical": 2.5},
    },
    "Alert-Only": {
        "min_persist_frames": 3,
        "global_min_gap_s": 2.5,
        "suppress_caution": True,
        "cooldowns_s": {"caution": 999999.0, "urgent": 6.0, "critical": 2.5},
    },
}


def _load_tts_cfg(config: dict[str, Any] | None = None) -> dict[str, Any]:
    base = {
        "enabled": bool(get("live_guidance", "tts", "enabled", default=True)),
        "default_preset": str(get("live_guidance", "tts", "default_preset", default="Balanced")),
        "min_persist_frames": int(get("live_guidance", "tts", "min_persist_frames", default=3)),
        "critical_immediate_conf": float(get("live_guidance", "tts", "critical_immediate_conf", default=0.55)),
        "global_min_gap_s": float(get("live_guidance", "tts", "global_min_gap_s", default=2.0)),
        "queue_maxlen": int(get("live_guidance", "tts", "queue_maxlen", default=2)),
        "ttl_s": float(get("live_guidance", "tts", "ttl_s", default=1.5)),
        "steady_state_delta_d_m": float(get("live_guidance", "tts", "steady_state_delta_d_m", default=-2.5)),
        "steady_state_delta_ttc_s": float(get("live_guidance", "tts", "steady_state_delta_ttc_s", default=-0.8)),
        "gap_shrink_escalation_frac": float(get("live_guidance", "tts", "gap_shrink_escalation_frac", default=0.35)),
        "ttc_escalation_s": float(get("live_guidance", "tts", "ttc_escalation_s", default=1.5)),
        "track_flicker_grace_s": float(get("live_guidance", "tts", "track_flicker_grace_s", default=1.2)),
        "cooldowns_s": {
            "caution": float(get("live_guidance", "tts", "cooldowns_s", "caution", default=10.0)),
            "urgent": float(get("live_guidance", "tts", "cooldowns_s", "urgent", default=5.0)),
            "critical": float(get("live_guidance", "tts", "cooldowns_s", "critical", default=2.5)),
        },
    }
    if config:
        for k, v in config.items():
            if k == "cooldowns_s" and isinstance(v, dict):
                base["cooldowns_s"].update({sk: float(sv) for sk, sv in v.items()})
            elif k in base and v is not None:
                base[k] = v
    return base


def _format_spoken_text(alert: dict[str, Any]) -> str:
    if alert.get("instruction"):
        return str(alert["instruction"])
    sev = str(alert.get("severity", "caution"))
    cls_lbl = str(alert.get("cls_spoken") or alert.get("cls") or "vehicle")
    zone_lbl = str(alert.get("zone_spoken") or alert.get("zone") or "ahead").replace("-", " ")
    dist = alert.get("distance_m")
    rec_kmh = alert.get("recommended_speed_kmh")
    if sev == "critical":
        if dist is not None:
            return f"Brake now! {cls_lbl.title()} {zone_lbl} at {float(dist):.0f} metres"
        return f"Brake now! {cls_lbl.title()} {zone_lbl}"
    if sev == "urgent":
        spd_part = f" to {float(rec_kmh):.0f} km/h" if rec_kmh is not None else ""
        dist_part = f" at {float(dist):.0f} metres" if dist is not None else ""
        return f"Slow down{spd_part}, {cls_lbl} {zone_lbl}{dist_part}"
    dist_part = f" at {float(dist):.0f} metres" if dist is not None else ""
    return f"Ease off, {cls_lbl} {zone_lbl}{dist_part}"


class TTSScheduler:
    """Anti-annoyance speech scheduler with bounded priority queue, TTL drop, and preemption."""

    def __init__(
        self,
        *,
        preset: str | None = None,
        enabled: bool | None = None,
        cooldown_override_s: float | None = None,
        config: dict[str, Any] | None = None,
    ):
        self._lock = threading.RLock()
        self._cfg = _load_tts_cfg(config)
        self.enabled = bool(self._cfg["enabled"] if enabled is None else enabled)
        self.preset = str(preset or self._cfg["default_preset"])
        self._suppress_caution = False
        self._cooldowns: dict[str, float] = dict(self._cfg["cooldowns_s"])
        self.min_persist_frames = int(self._cfg["min_persist_frames"])
        self.global_min_gap_s = float(self._cfg["global_min_gap_s"])
        self.queue_maxlen = max(1, int(self._cfg["queue_maxlen"]))
        self.ttl_s = float(self._cfg["ttl_s"])

        self.set_preset(self.preset, cooldown_override_s=cooldown_override_s)
        if config and preset is None:
            if config.get("min_persist_frames") is not None:
                self.min_persist_frames = int(config["min_persist_frames"])
            if config.get("global_min_gap_s") is not None:
                self.global_min_gap_s = float(config["global_min_gap_s"])
            if cooldown_override_s is None and isinstance(config.get("cooldowns_s"), dict):
                self._cooldowns.update({sk: float(sv) for sk, sv in config["cooldowns_s"].items()})

        # FSM tracking state
        self._step_no = 0
        self._persist: dict[tuple[Any, str, str], tuple[int, int, float]] = {}
        self._spoken_by_key: dict[tuple[Any, str, str], dict[str, Any]] = {}
        self._spoken_by_zone_cls: dict[tuple[str, str], dict[str, Any]] = {}
        self._last_spoken_global_t: float | None = None
        self._active_utterance: dict[str, Any] | None = None
        self._queue: deque[dict[str, Any]] = deque()
        self._event_seq = 0

        # Telemetry counters
        self.spoken_count = 0
        self.suppressed_count = 0
        self.preempted_count = 0
        self.dropped_ttl_count = 0

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self.enabled = bool(enabled)
            if not self.enabled:
                self._queue.clear()
                self._active_utterance = None

    def set_preset(self, preset: str, *, cooldown_override_s: float | None = None) -> None:
        with self._lock:
            matched = None
            for name in PRESET_DEFAULTS:
                if name.lower() == str(preset).strip().lower():
                    matched = name
                    break
            if matched is None:
                matched = "Balanced"
            self.preset = matched
            spec = PRESET_DEFAULTS[matched]
            self.min_persist_frames = int(spec["min_persist_frames"])
            self.global_min_gap_s = float(spec["global_min_gap_s"])
            self._suppress_caution = bool(spec["suppress_caution"])
            self._cooldowns = dict(spec["cooldowns_s"])
            if cooldown_override_s is not None and math.isfinite(float(cooldown_override_s)):
                c_val = max(1.0, float(cooldown_override_s))
                if not self._suppress_caution:
                    self._cooldowns["caution"] = c_val
                self._cooldowns["urgent"] = max(2.0, min(c_val, 0.5 * c_val))

    def reset(self) -> None:
        with self._lock:
            self._step_no = 0
            self._persist.clear()
            self._spoken_by_key.clear()
            self._spoken_by_zone_cls.clear()
            self._last_spoken_global_t = None
            self._active_utterance = None
            self._queue.clear()
            self.spoken_count = 0
            self.suppressed_count = 0
            self.preempted_count = 0
            self.dropped_ttl_count = 0

    def _prune_expired(self, now: float) -> None:
        kept: deque[dict[str, Any]] = deque()
        while self._queue:
            ev = self._queue.popleft()
            if now - float(ev["timestamp_s"]) > self.ttl_s:
                self.dropped_ttl_count += 1
            else:
                kept.append(ev)
        self._queue = kept

    def _enqueue_event(self, ev: dict[str, Any], now: float) -> bool:
        """Insert event into bounded priority queue (maxlen=2), handling preemption & stale drops."""
        self._prune_expired(now)
        prio = int(ev["priority"])
        preempted = False

        if prio >= SEVERITY_PRIORITY["critical"]:
            # Critical preempts any queued or active lower-severity utterance
            dropped_q = [q for q in self._queue if int(q["priority"]) < prio]
            if dropped_q:
                self.preempted_count += len(dropped_q)
                preempted = True
                self._queue = deque(q for q in self._queue if int(q["priority"]) >= prio)
            if (
                self._active_utterance is not None
                and int(self._active_utterance["priority"]) < prio
                and now - float(self._active_utterance["timestamp_s"]) < 2.0
            ):
                self.preempted_count += 1
                preempted = True
                self._active_utterance = None
            ev["preempts_active"] = preempted

        # Deduplicate queued item with same (zone, cls) by keeping higher priority / fresher item
        for i, q in enumerate(self._queue):
            if q["zone"] == ev["zone"] and q["cls"] == ev["cls"]:
                if prio >= int(q["priority"]):
                    del self._queue[i]
                else:
                    self.suppressed_count += 1
                    return False
                break

        if len(self._queue) >= self.queue_maxlen:
            # Evict lowest-priority / oldest queued item if incoming has >= priority
            worst_idx = min(
                range(len(self._queue)),
                key=lambda idx: (int(self._queue[idx]["priority"]), float(self._queue[idx]["timestamp_s"])),
            )
            if prio > int(self._queue[worst_idx]["priority"]) or (
                prio == int(self._queue[worst_idx]["priority"])
            ):
                if prio > int(self._queue[worst_idx]["priority"]):
                    self.preempted_count += 1
                    ev["preempts_active"] = True
                else:
                    self.suppressed_count += 1
                del self._queue[worst_idx]
            else:
                self.suppressed_count += 1
                return False

        self._queue.append(ev)
        # Keep highest-priority first, then freshest
        ordered = sorted(
            self._queue,
            key=lambda item: (-int(item["priority"]), -float(item["timestamp_s"])),
        )
        self._queue = deque(ordered[: self.queue_maxlen])
        return True

    def enqueue(self, alert: dict[str, Any], timestamp_s: float, *, bypass_gates: bool = False) -> dict[str, Any] | None:
        """Manually enqueue an alert into the bounded TTS queue (useful for preemption/TTL tests)."""
        with self._lock:
            if not self.enabled:
                return None
            sev = str(alert.get("severity", "clear")).lower()
            if sev not in SEVERITY_PRIORITY or sev == "clear":
                return None
            self._event_seq += 1
            ev = {
                "event_id": f"tts_{self._event_seq}_{uuid.uuid4().hex[:6]}",
                "priority": SEVERITY_PRIORITY[sev],
                "severity": sev,
                "zone": str(alert.get("zone", "front")),
                "cls": str(alert.get("cls", "car")),
                "track_id": alert.get("track_id", alert.get("id")),
                "distance_m": alert.get("distance_m"),
                "recommended_speed_kmh": alert.get("recommended_speed_kmh"),
                "text": _format_spoken_text(alert),
                "timestamp_s": round(float(timestamp_s), 3),
                "preempts_active": False,
                "reason": str(alert.get("reason") or ("manual_enqueue" if bypass_gates else "hazard_detected")),
            }
            if self._enqueue_event(ev, float(timestamp_s)):
                return ev
            return None

    def pop_next(self, now_s: float) -> dict[str, Any] | None:
        """Pop the highest-priority non-expired utterance from the queue, honoring global anti-chatter gap."""
        with self._lock:
            now = float(now_s)
            self._prune_expired(now)
            if not self._queue:
                return None
            top = self._queue[0]
            if (
                int(top["priority"]) < SEVERITY_PRIORITY["critical"]
                and self._last_spoken_global_t is not None
                and (now - self._last_spoken_global_t) < self.global_min_gap_s
            ):
                return None
            ev = self._queue.popleft()
            self._last_spoken_global_t = now
            self._active_utterance = ev
            self.spoken_count += 1
            return ev

    def _is_genuine_escalation(
        self,
        prev_rec: dict[str, Any],
        sev: str,
        dist_m: float | None,
        ttc_s: float | None,
    ) -> tuple[bool, str]:
        if SEVERITY_PRIORITY[sev] > SEVERITY_PRIORITY.get(str(prev_rec.get("severity", "clear")), 0):
            return True, "severity_escalation"
        if (
            ttc_s is not None
            and math.isfinite(ttc_s)
            and ttc_s < self._cfg["ttc_escalation_s"]
            and (prev_rec.get("ttc_s") is None or float(prev_rec["ttc_s"]) >= self._cfg["ttc_escalation_s"])
        ):
            return True, "ttc_escalation"
        prev_d = prev_rec.get("distance_m")
        if (
            dist_m is not None
            and prev_d is not None
            and float(prev_d) > 0.5
            and dist_m <= (1.0 - self._cfg["gap_shrink_escalation_frac"]) * float(prev_d)
        ):
            return True, "gap_shrink_escalation"
        return False, ""

    def _is_steady_state(
        self,
        prev_rec: dict[str, Any],
        sev: str,
        dist_m: float | None,
        ttc_s: float | None,
    ) -> bool:
        if str(prev_rec.get("severity")) != sev:
            return False
        prev_d = prev_rec.get("distance_m")
        prev_ttc = prev_rec.get("ttc_s")
        d_ok = True
        if dist_m is not None and prev_d is not None:
            d_ok = (float(dist_m) - float(prev_d)) > self._cfg["steady_state_delta_d_m"]
        ttc_ok = True
        if ttc_s is not None and prev_ttc is not None:
            ttc_ok = (float(ttc_s) - float(prev_ttc)) > self._cfg["steady_state_delta_ttc_s"]
        return d_ok and ttc_ok

    def step(self, timestamp_s: float, alerts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Evaluate current frame's directional alerts and return TTSEvents emitted now."""
        with self._lock:
            now = float(timestamp_s)
            self._step_no += 1
            self._prune_expired(now)

            if not self.enabled:
                return []

            seen_keys: set[tuple[Any, str, str]] = set()
            for alert in alerts:
                if not isinstance(alert, dict):
                    continue
                sev = str(alert.get("severity", "clear")).lower()
                if sev not in SEVERITY_PRIORITY or sev == "clear":
                    continue
                if alert.get("parked_static"):
                    continue
                if sev == "caution" and self._suppress_caution:
                    self.suppressed_count += 1
                    continue

                zone = str(alert.get("zone", "front"))
                if zone == "rear":
                    continue
                cls_spoken = str(alert.get("cls_spoken") or alert.get("cls") or "vehicle")
                tid = alert.get("track_id", alert.get("id"))
                key = (tid if tid is not None else zone, cls_spoken, zone)
                seen_keys.add(key)

                conf = float(alert.get("confidence", 0.7)) if alert.get("confidence") is not None else 0.7
                if not math.isfinite(conf):
                    conf = 0.0
                raw_d = alert.get("distance_m")
                dist_m = float(raw_d) if (raw_d is not None and math.isfinite(float(raw_d))) else None
                raw_ttc = alert.get("ttc_ego_s", alert.get("ttc"))
                ttc_s = float(raw_ttc) if (raw_ttc is not None and math.isfinite(float(raw_ttc))) else None

                # 1. Persistence gate (immediate for high-conf critical or escalating known hazard)
                prev_hits, prev_step, prev_t = self._persist.get(key, (0, -999, now))
                consecutive = (self._step_no - prev_step <= 1) and (now - prev_t <= 1.0)
                hits = (prev_hits + 1) if consecutive else 1
                self._persist[key] = (hits, self._step_no, now)

                cooldown_s = float(self._cooldowns.get(sev, 5.0))
                prev_rec = self._spoken_by_key.get(key)
                if prev_rec is None:
                    zc = self._spoken_by_zone_cls.get((zone, cls_spoken))
                    if zc is not None and (now - float(zc["timestamp_s"])) < max(cooldown_s, self._cfg["track_flicker_grace_s"]):
                        prev_rec = zc

                escalated, esc_reason = (
                    self._is_genuine_escalation(prev_rec, sev, dist_m, ttc_s)
                    if prev_rec is not None
                    else (False, "")
                )
                immediate_critical = sev == "critical" and conf >= self._cfg["critical_immediate_conf"]
                if not immediate_critical and not escalated and hits < self.min_persist_frames:
                    continue

                # 2. Per-severity cooldown + steady-state suppression + tracker-ID flicker fallback
                reason = "new_hazard"
                if prev_rec is not None:
                    elapsed = now - float(prev_rec["timestamp_s"])
                    if escalated:
                        reason = esc_reason
                    elif elapsed < cooldown_s:
                        # Within cooldown window: steady-state or non-escalating repeat is suppressed
                        self.suppressed_count += 1
                        continue
                    elif self._is_steady_state(prev_rec, sev, dist_m, ttc_s):
                        # Cooldown expired: allow at most one reminder per cooldown window
                        reason = "cooldown_reminder"
                    else:
                        reason = "hazard_update"

                # 3. Enqueue into bounded priority queue (handles critical preemption & maxlen=2)
                self._event_seq += 1
                ev = {
                    "event_id": f"tts_{self._event_seq}_{uuid.uuid4().hex[:6]}",
                    "priority": SEVERITY_PRIORITY[sev],
                    "severity": sev,
                    "zone": zone,
                    "cls": str(alert.get("cls", cls_spoken)),
                    "track_id": tid,
                    "distance_m": round(dist_m, 2) if dist_m is not None else None,
                    "recommended_speed_kmh": alert.get("recommended_speed_kmh"),
                    "text": _format_spoken_text(alert),
                    "timestamp_s": round(now, 3),
                    "preempts_active": False,
                    "reason": reason,
                }
                self._enqueue_event(ev, now)

            # Prune stale persistence entries
            for k in [k for k, (_, step_k, t_k) in self._persist.items() if k not in seen_keys and (now - t_k > 2.0 or self._step_no - step_k > 10)]:
                del self._persist[k]

            # Dispatch ready utterances from bounded priority queue
            emitted: list[dict[str, Any]] = []
            while self._queue:
                top = self._queue[0]
                is_crit = int(top["priority"]) >= SEVERITY_PRIORITY["critical"]
                if (
                    not is_crit
                    and self._last_spoken_global_t is not None
                    and (now - self._last_spoken_global_t) < self.global_min_gap_s
                ):
                    # Non-critical blocked by global anti-chatter gap; keep in queue until TTL or gap clears
                    break
                chosen = self._queue.popleft()
                self._last_spoken_global_t = now
                self._active_utterance = chosen
                self.spoken_count += 1

                # Record spoken state for cooldown & steady-state suppression
                tid_c = chosen.get("track_id")
                zone_c = chosen["zone"]
                cls_spoken_c = _cls_spoken_from_cls(chosen["cls"])
                key_c = (tid_c if tid_c is not None else zone_c, cls_spoken_c, zone_c)
                # Find matching distance/TTC from input alerts
                match_d = chosen.get("distance_m")
                match_ttc = None
                for a in alerts:
                    if a.get("track_id") == tid_c and a.get("zone") == zone_c:
                        match_ttc = a.get("ttc_ego_s", a.get("ttc"))
                        break
                rec = {
                    "timestamp_s": now,
                    "severity": chosen["severity"],
                    "distance_m": match_d,
                    "ttc_s": float(match_ttc) if (match_ttc is not None and math.isfinite(float(match_ttc))) else None,
                }
                self._spoken_by_key[key_c] = rec
                self._spoken_by_zone_cls[(zone_c, cls_spoken_c)] = rec
                emitted.append(chosen)
                # Emit at most one utterance per frame tick to prevent chatter bursts
                break

            active_cooldowns = [
                float(v)
                for k, v in self._cooldowns.items()
                if not (self._suppress_caution and k == "caution") and math.isfinite(float(v))
            ]
            stale_after_s = max(60.0, max(active_cooldowns, default=10.0) * 2.0)
            for k in [k for k, rec in self._spoken_by_key.items() if (now - float(rec["timestamp_s"])) > stale_after_s]:
                del self._spoken_by_key[k]
            for k in [k for k, rec in self._spoken_by_zone_cls.items() if (now - float(rec["timestamp_s"])) > stale_after_s]:
                del self._spoken_by_zone_cls[k]

            return emitted

    @property
    def queue_depth(self) -> int:
        with self._lock:
            return len(self._queue)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "preset": self.preset,
                "spoken_count": self.spoken_count,
                "suppressed_count": self.suppressed_count,
                "preempted_count": self.preempted_count,
                "dropped_ttl_count": self.dropped_ttl_count,
                "queue_depth": len(self._queue),
                "cooldowns_s": dict(self._cooldowns),
                "global_min_gap_s": self.global_min_gap_s,
                "min_persist_frames": self.min_persist_frames,
            }


def _cls_spoken_from_cls(cls_name: str) -> str:
    if cls_name == "person":
        return "pedestrian"
    if cls_name == "bicycle":
        return "cyclist"
    return cls_name
