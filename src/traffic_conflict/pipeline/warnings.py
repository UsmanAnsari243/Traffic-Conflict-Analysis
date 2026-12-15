"""Stateful Real-Time Predictive Safety Warning Engine with Deduplication & Escalation."""
from __future__ import annotations

import functools
import logging
import math
import threading
import time
import uuid
from collections import deque
from typing import Any

from ..storage.db import upsert_warning

VALID_STATES = frozenset({
    "normal",
    "developing_risk",
    "warning",
    "critical",
    "resolved",
    "expired",
    "suppressed",
    "acknowledged",
})

SEVERITY_RANK = {"normal": 0, "developing_risk": 1, "warning": 2, "critical": 3}


def _classify_warning_state(
    risk: float,
    confidence: float,
    ttc: float | None,
    vru: bool,
    escalation_rate: float,
) -> tuple[str, str]:
    """Map continuous risk + confidence + TTC + escalation into stateful warning tier & label."""
    conf_ok = confidence >= 0.42
    critical_ttc = ttc is not None and math.isfinite(ttc) and (ttc < (1.6 if vru else 1.2))
    if (risk >= 62.0 and conf_ok) or (critical_ttc and risk >= 48.0 and conf_ok):
        return "critical", "high"
    if (risk >= 36.0 and conf_ok) or (vru and risk >= 30.0 and conf_ok):
        return "warning", "medium"
    if risk >= 18.0 or escalation_rate >= 6.0:
        return "developing_risk", "low" if confidence >= 0.4 else "low_confidence"
    return "normal", "safe"


def _locked(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


class WarningLifecycleEngine:
    """Manages per-(camera, pair) developing conflicts across frames without alert flooding.

    Guarantees:
    - Continuous interactions reuse ONE active warning_id rather than spamming duplicate alerts.
    - Genuine escalations (developing_risk -> warning -> critical or >= +15 risk jump) update immediately.
    - Requires configurable persistence frames before elevating transient noise unless critical TTC fires.
    - Cleans up and resolves/expires finished encounters into SQLite storage.
    """

    def __init__(
        self,
        *,
        camera_id: str = "default",
        intersection_id: str = "",
        persist_frames: int = 2,
        resolve_grace_s: float = 1.5,
        expire_after_s: float = 4.0,
        persist_to_db: bool = True,
    ):
        self.camera_id = str(camera_id or "default")
        self.intersection_id = str(intersection_id or "")
        self.persist_frames = max(1, int(persist_frames))
        self.resolve_grace_s = float(resolve_grace_s)
        self.expire_after_s = float(expire_after_s)
        self.persist_to_db = bool(persist_to_db)
        self._active: dict[tuple[int, int], dict[str, Any]] = {}
        self._pending_hits: dict[tuple[int, int], tuple[int, float, int]] = {}   # hits, last hit time and step
        self._step_no = 0
        self._lock = threading.RLock()     # the camera thread and HTTP actions both change warnings
        self._history: deque[dict[str, Any]] = deque(maxlen=200)
        self._last_db_flush: dict[str, float] = {}

    def _pair_key(self, id_a: int, id_b: int) -> tuple[int, int]:
        return (min(int(id_a), int(id_b)), max(int(id_a), int(id_b)))

    def _flush_db(self, rec: dict[str, Any], force: bool = False) -> None:
        if not self.persist_to_db:
            return
        wid = rec["warning_id"]
        now = time.monotonic()
        if not force and (now - self._last_db_flush.get(wid, 0.0)) < 0.75:
            return
        try:
            upsert_warning(rec)
            self._last_db_flush[wid] = now
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).debug("warning DB flush skipped: %s", exc)

    @_locked
    def step(
        self,
        timestamp_s: float,
        interactions: list[dict[str, Any]],
        *,
        frame_idx: int = 0,
        visible_ids: set[int] | None = None,
    ) -> dict[str, Any]:
        """Advance warning FSM on the current frame's predicted/observed interactions."""
        ts = float(timestamp_s)
        self._step_no += 1
        seen_keys: set[tuple[int, int]] = set()
        transitions: list[dict[str, Any]] = []

        for item in interactions:
            id_a = int(item.get("id_a", 0))
            id_b = int(item.get("id_b", 0))
            key = self._pair_key(id_a, id_b)
            seen_keys.add(key)

            risk = float(item.get("risk", 0.0))
            raw_conf = item.get("confidence")
            conf = float(raw_conf) if raw_conf is not None else None
            if conf is not None and not math.isfinite(conf):
                conf = None
            # unknown confidence is stored as unknown; for tiering it cannot reach warning or critical
            tier_conf = conf if conf is not None else 0.0
            raw_uncertainty = item.get("uncertainty_m")
            unc_m = float(raw_uncertainty) if raw_uncertainty is not None else None
            if unc_m is not None and (not math.isfinite(unc_m) or unc_m < 0.0):
                unc_m = None
            ttc_raw = item.get("ttc")
            ttc = float(ttc_raw) if ttc_raw is not None and math.isfinite(float(ttc_raw)) else None
            vru = bool(item.get("vru_involved", False))

            cur = self._active.get(key)
            prev_risk = float(cur["risk_score"]) if cur is not None else risk
            dt = max(0.05, ts - float(cur["last_seen_t"])) if cur is not None else 0.1
            esc_rate = (risk - prev_risk) / dt if cur is not None else 0.0

            target_state, sev = _classify_warning_state(risk, tier_conf, ttc, vru, esc_rate)
            if target_state == "normal":
                self._pending_hits.pop(key, None)
                if (
                    cur is not None
                    and cur["state"] in ("developing_risk", "warning", "critical", "acknowledged")
                    and (ts - float(cur.get("last_hot_t", ts))) >= self.resolve_grace_s
                ):
                    cur["state"] = "resolved"
                    cur["last_seen_t"] = ts
                    transitions.append({"warning_id": cur["warning_id"], "state": "resolved", "reason": "risk_cleared"})
                    self._flush_db(cur, force=True)
                    self._retire(key)
                continue

            hits, last_hit, last_step = self._pending_hits.get(key, (0, ts, self._step_no))
            # persistence means consecutive frames: a missed one, or a long stall, starts the count again
            consecutive = self._step_no - last_step <= 1 and ts - last_hit <= self.resolve_grace_s
            hits = hits + 1 if consecutive else 1
            self._pending_hits[key] = (hits, ts, self._step_no)
            immediate_critical = target_state == "critical"
            if cur is None and not immediate_critical and hits < self.persist_frames:
                continue

            ev_type = str(item.get("event_type") or item.get("conflict_type") or ("vru_conflict" if vru else "vehicle_conflict"))
            evidence = {
                "frame": int(frame_idx),
                "ttc_s": round(ttc, 2) if ttc is not None else None,
                "min_ttc_s": min((round(float(v), 2) for v in (ttc, cur and cur.get("min_ttc")) if v is not None), default=None),
                "distance_m": item.get("distance"),
                "closing_speed_mps": item.get("closing_speed"),
                "psd": item.get("psd"),
                "delta_v_kmh": item.get("delta_v_kmh"),
                "prediction": item.get("prediction"),
                "escalation_rate_per_s": round(esc_rate, 2),
                "statement_type": "predictive_risk_warning" if tier_conf < 0.8 else "high_confidence_hazard_warning",
                "uncertainty_note": (
                    f"Localization uncertainty ±{unc_m:.2f} m; surrogate conflict alert, not certainty."
                    if unc_m is not None
                    else "Localization uncertainty was not measured; surrogate conflict alert, not certainty."
                ),
            }

            if cur is None:
                wid = f"warn_{self.camera_id}_{key[0]}_{key[1]}_{uuid.uuid4().hex[:6]}"
                rec: dict[str, Any] = {
                    "warning_id": wid,
                    "camera_id": self.camera_id,
                    "intersection_id": self.intersection_id,
                    "job_id": "",
                    "state": target_state,
                    "event_type": ev_type,
                    "severity": sev,
                    "risk_score": round(risk, 1),
                    "confidence": round(conf, 3) if conf is not None else None,
                    "uncertainty_m": round(unc_m, 3) if unc_m is not None else None,
                    "track_a": key[0],
                    "track_b": key[1],
                    "cls_a": str(item.get("cls_a") or ""),
                    "cls_b": str(item.get("cls_b") or ""),
                    "movement": str(item.get("movement") or ""),
                    "min_ttc": round(ttc, 2) if ttc is not None else None,
                    "distance_m": round(float(item["distance"]), 2) if item.get("distance") is not None else None,
                    "closing_speed_mps": round(float(item["closing_speed"]), 2) if item.get("closing_speed") is not None else None,
                    "delta_v_kmh": round(float(item["delta_v_kmh"]), 1) if item.get("delta_v_kmh") is not None else None,
                    "vru_involved": vru,
                    "evidence": evidence,
                    "first_seen_t": round(ts, 2),
                    "last_seen_t": round(ts, 2),
                    "last_hot_t": ts,
                    "updates": 1,
                }
                self._active[key] = rec
                transitions.append({"warning_id": wid, "state": target_state, "reason": "new_warning"})
                self._flush_db(rec, force=True)
            else:
                old_state = cur["state"]
                # Preserve acknowledged/suppressed UNLESS genuinely escalating to a strictly higher tier
                # an acknowledged record keeps the tier it was acknowledged at
                base_state = cur.get("acked_state", old_state) if old_state in ("acknowledged", "suppressed") else old_state
                escalated = SEVERITY_RANK.get(target_state, 0) > SEVERITY_RANK.get(base_state, 0)
                if old_state not in ("acknowledged", "suppressed") or escalated:
                    cur["state"] = target_state
                cur["event_type"] = ev_type
                cur["severity"] = sev if escalated or cur["state"] not in ("acknowledged", "suppressed") else cur["severity"]
                cur["risk_score"] = round(max(float(cur["risk_score"]), risk) if target_state != "developing_risk" else risk, 1)
                cur["confidence"] = round(conf, 3) if conf is not None else None
                cur["uncertainty_m"] = round(unc_m, 3) if unc_m is not None else None
                if ttc is not None:
                    cur["min_ttc"] = round(min(ttc, float(cur["min_ttc"])) if cur.get("min_ttc") is not None else ttc, 2)
                if item.get("distance") is not None:
                    cur["distance_m"] = round(float(item["distance"]), 2)
                if item.get("closing_speed") is not None:
                    cur["closing_speed_mps"] = round(float(item["closing_speed"]), 2)
                cur["evidence"] = evidence
                cur["last_seen_t"] = round(ts, 2)
                cur["last_hot_t"] = ts
                cur["updates"] = int(cur.get("updates", 1)) + 1
                if cur["state"] != old_state:
                    transitions.append({"warning_id": cur["warning_id"], "state": cur["state"], "from": old_state, "reason": "escalated" if escalated else "updated"})
                    self._flush_db(cur, force=True)
                else:
                    self._flush_db(cur, force=False)

        # Expire disappeared tracks
        for key in list(self._active.keys()):
            if key in seen_keys:
                continue
            cur = self._active[key]
            quiet_s = ts - float(cur["last_seen_t"])
            if visible_ids is not None and set(key) <= visible_ids and quiet_s >= self.resolve_grace_s:
                # both road users are still tracked but the pair is no longer reported as risky
                transitions.append(self._close(key, "resolved", "risk_cleared"))
            elif quiet_s >= self.expire_after_s:
                transitions.append(self._close(key, "expired", "tracks_left_fov"))

        # a pair that stopped appearing would otherwise be remembered for the life of the stream
        for key in [k for k, (_, last, _) in self._pending_hits.items() if ts - last > self.resolve_grace_s]:
            del self._pending_hits[key]

        active_list = sorted(
            [
                {k: v for k, v in rec.items() if k not in ("last_hot_t", "acked_state")}
                for rec in self._active.values()
                if rec["state"] in ("developing_risk", "warning", "critical")
            ],
            key=lambda r: (-SEVERITY_RANK.get(r["state"], 0), -float(r["risk_score"])),
        )
        return {
            "active_warnings": active_list,
            "critical_count": sum(1 for w in active_list if w["state"] == "critical"),
            "warning_count": sum(1 for w in active_list if w["state"] == "warning"),
            "developing_count": sum(1 for w in active_list if w["state"] == "developing_risk"),
            "transitions": transitions,
        }

    def _close(self, key: tuple[int, int], state: str, reason: str) -> dict[str, Any]:
        rec = self._active[key]
        rec["state"] = state
        self._flush_db(rec, force=True)
        self._retire(key)
        self._pending_hits.pop(key, None)
        return {"warning_id": rec["warning_id"], "state": state, "reason": reason}

    def _retire(self, key: tuple[int, int]) -> None:
        """Move a finished warning to the bounded history and drop its bookkeeping."""
        rec = self._active.pop(key)
        self._history.append(rec)
        self._last_db_flush.pop(rec["warning_id"], None)

    @_locked
    def close(self, reason: str = "stream_stopped") -> list[dict[str, Any]]:
        """Expire everything still active, so a stopped stream leaves no open warnings behind."""
        self._pending_hits.clear()
        return [self._close(key, "expired", reason) for key in list(self._active)]

    @_locked
    def acknowledge(self, warning_id: str, new_state: str = "acknowledged") -> dict[str, Any] | None:
        if new_state not in ("acknowledged", "suppressed", "resolved"):
            raise ValueError(f"Unsupported manual transition: {new_state!r}")
        for key, rec in list(self._active.items()):
            if rec["warning_id"] == warning_id:
                if rec["state"] not in ("acknowledged", "suppressed"):
                    rec["acked_state"] = rec["state"]
                rec["state"] = new_state
                self._flush_db(rec, force=True)
                if new_state == "resolved":
                    self._retire(key)
                return {k: v for k, v in rec.items() if k not in ("last_hot_t", "acked_state")}
        return None
