"""FastAPI Observatory Web App for the Multi-Satellite Cosmic Anomaly Engine (Port 8770)."""

from __future__ import annotations

import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

import time
from .kaggle_bridge import (
    check_kaggle_job_status,
    dispatch_suspicious_to_kaggle,
    load_bridge_state,
    pull_kaggle_deep_results,
    select_suspicious_queue,
)
from .live_discovery import discover_live_exotic_batch
from .live_telemetry import AGENT_LIVE
from .memory import PROJECT_ROOT, init_db, list_targets
from .missions import fetch_multiband_sky_image
from .pipeline import EXOTIC_CATALOG, TARGETS_DIR, analyze_cosmic_target
from .registry import load_registry

STATIC_DIR = Path(__file__).resolve().parent / "static"
TRAINED_DIR = PROJECT_ROOT / "models_trained"


class ScanCoordinator:
    def __init__(self) -> None:
        self.running = False
        self.stop_flag = False
        self.done = 0
        self.total = len(EXOTIC_CATALOG)
        self.current = ""
        self.cycle = 0

    def start_missing(self) -> None:
        if self.running:
            return
        self.stop_flag = False
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self) -> None:
        self.stop_flag = True

    def _run(self) -> None:
        try:
            # 1. Scan curated calibration benchmarks first if missing
            self.total = len(EXOTIC_CATALOG)
            self.done = 0
            for item in EXOTIC_CATALOG:
                if self.stop_flag:
                    return
                fpath = TARGETS_DIR / f"{item['target_key']}.json"
                if fpath.exists():
                    self.done += 1
                    continue
                self.current = item["name"]
                try:
                    analyze_cosmic_target(
                        name=item["name"],
                        ra=item["ra"],
                        dec=item["dec"],
                        tic_id=item.get("tic_id"),
                        target_key=item["target_key"],
                    )
                except Exception:
                    pass
                self.done += 1

            # 2. Continuous Autonomous Multi-Satellite Sky Discovery Loop (Gaia + AllWISE + 4-Band Vision!)
            AGENT_LIVE.set_scanner_state(running=True, mode="OTONOM_TARAMA", cycle=0, done=self.done, total=self.total)
            while not self.stop_flag:
                self.cycle += 1
                AGENT_LIVE.set_scanner_state(running=True, mode="OTONOM_TARAMA", cycle=self.cycle, done=0, total=8)
                self.current = f"Yeni gökyüzü bölgesi taranıyor (Gaia + AllWISE, Tur #{self.cycle})..."
                AGENT_LIVE.record_event(
                    f"Gökyüzü Keşif Turu #{self.cycle}",
                    "gea.esac.esa.int",
                    "Yeni Dilim Seçimi",
                    "ESA Gaia yüksek-RUWE/kaçak yıldız + NASA IRSA AllWISE aşırı IR keşfediliyor...",
                    status="CANLI",
                )
                batch = discover_live_exotic_batch(limit=8)
                self.total = len(batch)
                self.done = 0
                for item in batch:
                    if self.stop_flag:
                        break
                    fpath = TARGETS_DIR / f"{item['target_key']}.json"
                    if fpath.exists():
                        self.done += 1
                        continue
                    self.current = item["name"]
                    AGENT_LIVE.set_scanner_state(running=True, mode="OTONOM_TARAMA", cycle=self.cycle, done=self.done, total=self.total)
                    try:
                        analyze_cosmic_target(
                            name=item["name"],
                            ra=item["ra"],
                            dec=item["dec"],
                            tic_id=item.get("tic_id"),
                            target_key=item["target_key"],
                        )
                    except Exception:
                        pass
                    self.done += 1
                    AGENT_LIVE.set_scanner_state(running=True, mode="OTONOM_TARAMA", cycle=self.cycle, done=self.done, total=self.total)
                    time.sleep(0.5)
                # Polite pause between autonomous discovery cycles
                for _ in range(15):
                    if self.stop_flag:
                        break
                    time.sleep(1.0)
        finally:
            self.running = False
            self.current = ""
            AGENT_LIVE.set_scanner_state(running=False, mode="BEKLEMEDE", cycle=self.cycle, done=self.done, total=self.total)


coord = ScanCoordinator()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        coord.start_missing()
    yield
    coord.stop()


app = FastAPI(title="Kozmik Anomali & Çoklu-Uydu Keşif Gözlemevi", version="1.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/agent-live")
def api_agent_live() -> JSONResponse:
    snap = AGENT_LIVE.snapshot()
    snap["running"] = bool(coord.running or snap["running"])
    snap["cycle"] = int(coord.cycle)
    snap["done"] = int(coord.done)
    snap["total"] = int(coord.total)
    return JSONResponse(snap)


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"status": "ok", "running": coord.running, "cycle": coord.cycle})


class TargetScanReq(BaseModel):
    name: str = Field(..., min_length=1)
    ra: float = Field(..., ge=0.0, le=360.0)
    dec: float = Field(..., ge=-90.0, le=90.0)
    tic_id: int | None = None


class KaggleDispatchReq(BaseModel):
    accelerator: str = Field("cpu")  # "cpu" | "gpu" | "tpu"
    min_score: int = Field(20, ge=0, le=100)
    max_targets: int = Field(12, ge=1, le=50)
    dry_run: bool = False


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/live-activity")
def api_live_activity() -> JSONResponse:
    reg = load_registry()
    cel = reg.get("celestial_objects") or []
    exo = reg.get("exoplanet_candidates") or []
    pap = reg.get("literature_papers") or []
    inst_counts: dict[str, int] = {}
    for p in pap:
        for tag in p.get("institution_tags") or []:
            inst_counts[tag] = inst_counts.get(tag, 0) + 1
    return JSONResponse(
        {
            "meta": reg.get("meta") or {},
            "scanner": {
                "running": coord.running,
                "done": coord.done,
                "total": coord.total,
                "current": coord.current,
                "cycle": coord.cycle,
            },
            "counts": {
                "celestial_total": len(cel),
                "high_exotic": sum(1 for x in cel if x.get("primary_class") == "EXOTIC_HIGH_PRIORITY"),
                "superluminal_total": sum(1 for x in cel if x.get("category") == "SUPERLUMINAL" or x.get("superluminal_metrics")),
                "exoplanets_total": len(exo),
                "papers_total": len(pap),
                "total_inspections": int((reg.get("meta") or {}).get("total_inspections") or 0),
            },
            "site_telemetry": reg.get("site_telemetry") or {},
            "activity_stream": (reg.get("activity_stream") or [])[:180],
            "ai_evolution": reg.get("ai_evolution") or {"latest_report": {}, "history": []},
            "institution_counts": dict(sorted(inst_counts.items(), key=lambda kv: kv[1], reverse=True)),
            "celestial_objects": cel,
            "exoplanet_candidates": exo,
            "literature_papers": pap,
        }
    )


@app.get("/api/targets")
def api_targets() -> JSONResponse:
    return JSONResponse(
        {
            "targets": list_targets(),
            "scanner": {
                "running": coord.running,
                "done": coord.done,
                "total": coord.total,
                "current": coord.current,
            },
        }
    )


@app.get("/api/target/{target_key}")
def api_target_detail(target_key: str) -> JSONResponse:
    p = TARGETS_DIR / f"{target_key}.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Hedef kaydı bulunamadı.")
    return JSONResponse(json.loads(p.read_text(encoding="utf-8")))


@app.post("/api/scan")
def api_scan(req: TargetScanReq) -> JSONResponse:
    try:
        rep = analyze_cosmic_target(name=req.name, ra=req.ra, dec=req.dec, tic_id=req.tic_id)
        return JSONResponse(rep)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/sky-band")
def api_sky_band(ra: float, dec: float, band: str = "dss2") -> Response:
    try:
        img = fetch_multiband_sky_image(ra=ra, dec=dec, band=band)
        return Response(content=img, media_type="image/jpeg")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.get("/api/kaggle/queue")
def api_kaggle_queue(min_score: int = 20) -> JSONResponse:
    q = select_suspicious_queue(min_score=min_score)
    return JSONResponse({"queue": q, "count": len(q), "state": load_bridge_state()})


@app.post("/api/kaggle/dispatch")
def api_kaggle_dispatch(req: KaggleDispatchReq) -> JSONResponse:
    res = dispatch_suspicious_to_kaggle(
        accelerator=req.accelerator,
        min_score=req.min_score,
        max_targets=req.max_targets,
        dry_run=req.dry_run,
    )
    return JSONResponse(res)


@app.get("/api/kaggle/status")
def api_kaggle_status() -> JSONResponse:
    return JSONResponse(check_kaggle_job_status())


@app.post("/api/kaggle/pull")
def api_kaggle_pull() -> JSONResponse:
    return JSONResponse(pull_kaggle_deep_results())


def _read_trained_json(filename: str, default: Any) -> Any:
    p = TRAINED_DIR / filename
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return default


@app.get("/api/ai-catalog")
def api_ai_catalog() -> JSONResponse:
    return JSONResponse(
        {
            "training_report": _read_trained_json("training_report.json", {}),
            "top_unconfirmed_planets": _read_trained_json("top_unconfirmed_planets.json", []),
            "kaggle_ood_exotics": _read_trained_json("top_exotic_discoveries.json", []),
            "research_kb": _read_trained_json("research_knowledge_base.json", {}),
            "evolution_history": _read_trained_json("evolution_history.json", []),
        }
    )


@app.post("/api/scanner/toggle")
def api_scanner_toggle() -> JSONResponse:
    if coord.running:
        coord.stop()
        return JSONResponse({"running": False, "message": "Otonom tarayıcı durduruluyor..."})
    coord.start_missing()
    return JSONResponse({"running": True, "message": "Otonom tarayıcı başlatıldı."})
