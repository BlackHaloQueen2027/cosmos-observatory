"""Thread-safe real-time agent telemetry ring buffer for /api/agent-live (Port 8770)."""

from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any


def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class LiveAgentTelemetry:
    """Shared /api/agent-live contract across all three local observatories."""

    def __init__(self, app_id: str, app_title: str, port: int, max_events: int = 120) -> None:
        self._lock = threading.Lock()
        self.app_id = app_id
        self.app_title = app_title
        self.port = int(port)
        self.running = False
        self.mode = "BEKLEMEDE"
        self.cycle = 0
        self.done = 0
        self.total = 0
        self._seq = 0
        self._step_started_mono: float | None = None
        self.current_target: dict[str, Any] | None = None
        self.current_step: dict[str, Any] | None = None
        self.last_completed: dict[str, Any] | None = None
        self._events: deque[dict[str, Any]] = deque(maxlen=max_events)

    def _format_coords(self, ra: float | None, dec: float | None) -> str:
        if ra is None or dec is None:
            return ""
        sign = "+" if dec >= 0 else ""
        return f"RA {ra:.4f}° · Dec {sign}{dec:.4f}°"

    def set_scanner_state(
        self,
        running: bool | None = None,
        mode: str | None = None,
        cycle: int | None = None,
        done: int | None = None,
        total: int | None = None,
    ) -> None:
        with self._lock:
            if running is not None:
                self.running = bool(running)
            if mode is not None:
                self.mode = str(mode)
            if cycle is not None:
                self.cycle = int(cycle)
            if done is not None:
                self.done = int(done)
            if total is not None:
                self.total = int(total)

    def begin_target(
        self,
        target_id: str,
        name: str,
        ra: float | None = None,
        dec: float | None = None,
        sky_preview_url: str = "",
        archive_url: str = "",
        mode: str | None = None,
    ) -> None:
        with self._lock:
            if mode is not None:
                self.mode = mode
            self.current_target = {
                "id": str(target_id),
                "name": str(name),
                "ra": round(float(ra), 5) if ra is not None else None,
                "dec": round(float(dec), 5) if dec is not None else None,
                "coords_label": self._format_coords(ra, dec),
                "sky_preview_url": str(sky_preview_url or ""),
                "archive_url": str(archive_url or ""),
            }
            self.current_step = {
                "step_index": 0,
                "step_total": 6,
                "progress_pct": 0,
                "stage_title_tr": "Çoklu-uydu inceleme hazırlanıyor...",
                "site_domain": "gea.esac.esa.int",
                "endpoint_or_engine": "Başlatılıyor",
                "detail_tr": f"{name} için 5 arşiv + 4-bant görü hattı açıldı.",
                "started_at_utc": _utc_now_str(),
                "elapsed_sec": 0.0,
            }
            self._step_started_mono = time.monotonic()

    def update_step(
        self,
        step_index: int,
        step_total: int,
        stage_title_tr: str,
        site_domain: str,
        endpoint_or_engine: str,
        detail_tr: str,
        latency_ms: float | None = None,
        status: str = "OK",
        ra: float | None = None,
        dec: float | None = None,
        sky_preview_url: str | None = None,
        archive_url: str | None = None,
        emit_event: bool = True,
    ) -> None:
        now_str = _utc_now_str()
        pct = int(round((max(0, min(step_index, step_total)) / max(1, step_total)) * 100))
        with self._lock:
            if self.current_target is not None:
                if ra is not None and dec is not None:
                    self.current_target["ra"] = round(float(ra), 5)
                    self.current_target["dec"] = round(float(dec), 5)
                    self.current_target["coords_label"] = self._format_coords(ra, dec)
                if sky_preview_url:
                    self.current_target["sky_preview_url"] = str(sky_preview_url)
                if archive_url:
                    self.current_target["archive_url"] = str(archive_url)
            self._step_started_mono = time.monotonic()
            self.current_step = {
                "step_index": int(step_index),
                "step_total": int(step_total),
                "progress_pct": pct,
                "stage_title_tr": str(stage_title_tr),
                "site_domain": str(site_domain),
                "endpoint_or_engine": str(endpoint_or_engine),
                "detail_tr": str(detail_tr),
                "started_at_utc": now_str,
                "elapsed_sec": 0.0,
            }
            target_lbl = self.current_target["name"] if self.current_target else "Sistem"
            if emit_event:
                self._seq += 1
                self._events.appendleft(
                    {
                        "seq": self._seq,
                        "ts_utc": now_str,
                        "target": target_lbl,
                        "site_domain": str(site_domain),
                        "stage_tr": str(stage_title_tr),
                        "detail_tr": str(detail_tr),
                        "latency_ms": int(round(latency_ms)) if latency_ms is not None else None,
                        "status": str(status),
                    }
                )

    def record_event(
        self,
        target: str,
        site_domain: str,
        stage_tr: str,
        detail_tr: str,
        latency_ms: float | None = None,
        status: str = "OK",
    ) -> None:
        with self._lock:
            self._seq += 1
            self._events.appendleft(
                {
                    "seq": self._seq,
                    "ts_utc": _utc_now_str(),
                    "target": str(target),
                    "site_domain": str(site_domain),
                    "stage_tr": str(stage_tr),
                    "detail_tr": str(detail_tr),
                    "latency_ms": int(round(latency_ms)) if latency_ms is not None else None,
                    "status": str(status),
                }
            )

    def finish_target(
        self,
        target_id: str,
        name: str,
        verdict_tr: str,
        score_label: str,
        elapsed_sec: float,
    ) -> None:
        now_str = _utc_now_str()
        with self._lock:
            self.last_completed = {
                "id": str(target_id),
                "name": str(name),
                "verdict_tr": str(verdict_tr),
                "score_label": str(score_label),
                "finished_at_utc": now_str,
                "elapsed_sec": round(float(elapsed_sec), 2),
                "sky_preview_url": (self.current_target or {}).get("sky_preview_url", ""),
                "ra": (self.current_target or {}).get("ra"),
                "dec": (self.current_target or {}).get("dec"),
            }
            if self.current_step is not None:
                self.current_step["progress_pct"] = 100
                self.current_step["detail_tr"] = f"Tamamlandı: {verdict_tr} ({score_label})"
            self._seq += 1
            self._events.appendleft(
                {
                    "seq": self._seq,
                    "ts_utc": now_str,
                    "target": str(name),
                    "site_domain": "cumulative_registry.json",
                    "stage_tr": "Tarama Tamamlandı",
                    "detail_tr": f"{verdict_tr} — {score_label}",
                    "latency_ms": int(round(elapsed_sec * 1000.0)),
                    "status": "TAMAM",
                }
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            step = dict(self.current_step) if self.current_step else None
            if step is not None and self._step_started_mono is not None:
                step["elapsed_sec"] = round(max(0.0, time.monotonic() - self._step_started_mono), 1)
            return {
                "app_id": self.app_id,
                "app_title": self.app_title,
                "port": self.port,
                "running": self.running,
                "mode": self.mode,
                "cycle": self.cycle,
                "done": self.done,
                "total": self.total,
                "current_target": dict(self.current_target) if self.current_target else None,
                "current_step": step,
                "last_completed": dict(self.last_completed) if self.last_completed else None,
                "recent_events": list(self._events),
            }


AGENT_LIVE = LiveAgentTelemetry(
    app_id="cosmos_anomaly_engine",
    app_title="Çoklu-Uydu & 4-Bant Görü Anomali Gözlemevi",
    port=8770,
)
