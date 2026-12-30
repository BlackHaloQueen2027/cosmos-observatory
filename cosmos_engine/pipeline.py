"""Multi-Satellite Orchestration Pipeline + Curated Exotic Calibration Catalog."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

from .exotic_detectors import (
    detect_asteroseismic_and_dip_anomalies,
    detect_upward_symmetric_lensing,
    evaluate_exotic_hypotheses,
)
from .image_vision import analyze_multiband_images
from .live_telemetry import AGENT_LIVE
from .memory import REPORTS_DIR, init_db, upsert_target
from .registry import upsert_live_cosmos_report
from .missions import (
    load_tess_lightcurve_for_anomaly,
    query_esa_gaia,
    query_nasa_heasarc_high_energy,
    query_nasa_irsa_wise,
    query_nasa_mast_missions,
)

TARGETS_DIR = REPORTS_DIR / "targets"
TARGETS_DIR.mkdir(parents=True, exist_ok=True)

# Real iconic astronomical targets spanning every exotic class for live calibration & discovery
EXOTIC_CATALOG: list[dict[str, Any]] = [
    {
        "target_key": "cygnus_x1",
        "name": "Cygnus X-1 (Kara Delik X-Işını İkilisi)",
        "tic_id": 102604645,
        "ra": 299.5903,
        "dec": 35.2016,
    },
    {
        "target_key": "beta_pictoris",
        "name": "Beta Pictoris (Öte-Kuyrukluyıldız & Enkaz Diski)",
        "tic_id": 270577175,
        "ra": 86.8212,
        "dec": -51.0665,
    },
    {
        "target_key": "gaia_bh1",
        "name": "Gaia BH1 (Sessiz Kara Delik İkilisi)",
        "tic_id": None,
        "ra": 262.1712,
        "dec": -0.5811,
    },
    {
        "target_key": "boyajian_star",
        "name": "Boyajian's Star / Tabby's Star (Düzensiz Sönme Anomalisi)",
        "tic_id": 185336364,
        "ra": 301.5644,
        "dec": 44.4569,
    },
    {
        "target_key": "pi_mensae",
        "name": "Pi Mensae (Standart Gezegenli Kontrol Yıldızı)",
        "tic_id": 261136679,
        "ra": 84.2993,
        "dec": -80.4646,
    },
]


def analyze_cosmic_target(
    name: str,
    ra: float,
    dec: float,
    tic_id: int | None = None,
    target_key: str | None = None,
    actor: str = "Yerel AI",
) -> dict[str, Any]:
    """Run all 5 space-mission queries + 6 exotic detectors and persist to SQLite Cosmic Memory."""
    t0 = time.time()
    init_db()
    tkey = target_key or (f"tic_{tic_id}" if tic_id else f"sky_{ra:.4f}_{dec:.4f}")
    sky_url = f"/api/sky-band?ra={ra:.5f}&dec={dec:.5f}&band=dss2"
    arch_url = f"https://aladin.cds.unistra.fr/AladinLite/?target={ra:.5f}%20{dec:.5f}&fov=0.06"
    AGENT_LIVE.begin_target(
        target_id=tkey,
        name=name,
        ra=ra,
        dec=dec,
        sky_preview_url=sky_url,
        archive_url=arch_url,
    )

    t1 = time.time()
    gaia = query_esa_gaia(ra, dec)
    AGENT_LIVE.update_step(
        1, 6,
        "ESA Gaia DR3 / MAST Ayna",
        "gea.esac.esa.int" if not gaia.get("mirror") else "mast.stsci.edu",
        "Astrometri, RUWE & HR Diyagramı",
        f"RUWE={gaia.get('ruwe')} · v_tan={gaia.get('v_tan_kms')} km/s · d={gaia.get('distance_pc')} pc",
        latency_ms=(time.time() - t1) * 1000.0,
    )

    t2 = time.time()
    wise = query_nasa_irsa_wise(ra, dec)
    AGENT_LIVE.update_step(
        2, 6,
        "NASA IRSA AllWISE Kızılötesi",
        "irsa.ipac.caltech.edu",
        "Orta-IR Toz & Değişkenlik",
        f"W1−W2={wise.get('w1_minus_w2')} · W1−W3={wise.get('w1_minus_w3')} · var={wise.get('var_flg') or '—'}",
        latency_ms=(time.time() - t2) * 1000.0,
    )

    t3 = time.time()
    heasarc = query_nasa_heasarc_high_energy(ra, dec)
    AGENT_LIVE.update_step(
        3, 6,
        "NASA HEASARC X/Gama-Işını",
        "heasarc.gsfc.nasa.gov",
        "XMM · Swift · Fermi-LAT",
        f"{heasarc.get('n_high_energy_matches', 0)} yüksek enerjili eşleşme",
        latency_ms=(time.time() - t3) * 1000.0,
    )

    t4 = time.time()
    mast = query_nasa_mast_missions(tic_id, ra, dec)
    lc_data = load_tess_lightcurve_for_anomaly(mast.get("latest_lc_url")) if mast.get("latest_lc_url") else {"available": False}
    AGENT_LIVE.update_step(
        4, 6,
        "NASA MAST & TESS Zaman Serisi",
        "mast.stsci.edu",
        "Mikro-Merceklenme & Sönme",
        f"{len(mast.get('tess_sectors') or [])} TESS sektörü · LC={'HAZIR' if lc_data.get('available') else 'yok'}",
        latency_ms=(time.time() - t4) * 1000.0,
    )

    if lc_data.get("available"):
        lensing = detect_upward_symmetric_lensing(lc_data["time"], lc_data["flux"])
        ts_anom = detect_asteroseismic_and_dip_anomalies(lc_data["time"], lc_data["flux"])
        # Downsample light curve for clean web plotting
        stride = max(1, len(lc_data["time"]) // 1600)
        lc_plot = {
            "available": True,
            "sector": lc_data.get("sector"),
            "time": [round(float(x), 4) for x in lc_data["time"][::stride]],
            "flux": [round(float(x), 6) for x in lc_data["flux"][::stride]],
        }
    else:
        lensing = {"detected": False, "peak_snr": 0.0}
        ts_anom = {"available": False}
        lc_plot = {"available": False}

    score, pclass, hypotheses = evaluate_exotic_hypotheses(gaia, wise, heasarc, mast, lensing, ts_anom)

    # Real 4-band astronomical image computer-vision analysis (DSS2, 2MASS, AllWISE, GALEX)
    t5 = time.time()
    vision = analyze_multiband_images(ra, dec)
    AGENT_LIVE.update_step(
        5, 6,
        "CDS HiPS 4-Bant Bilgisayarlı Görü",
        "alasky.cds.unistra.fr",
        "DSS2 · 2MASS · AllWISE · GALEX CV",
        f"{len(vision.get('vision_flags') or [])} görsel bayrak (+{vision.get('vision_score', 0)} puan)",
        latency_ms=(time.time() - t5) * 1000.0,
    )
    for vf in vision.get("vision_flags") or []:
        hypotheses.append(
            {
                "code": vf["code"],
                "title_tr": vf["title_tr"],
                "strength": "YÜKSEK" if vf["points"] >= 16 else "ORTA",
                "points": vf["points"],
                "evidence_tr": vf["evidence_tr"],
            }
        )
    score = int(min(100, score + int(vision.get("vision_score", 0))))
    if score >= 45:
        pclass = "EXOTIC_HIGH_PRIORITY"
    elif score >= 20:
        pclass = "RULE_BREAKER_CANDIDATE"
    else:
        pclass = "STANDARD_BASELINE"

    missions_hit = {
        "ESA_Gaia": bool(gaia.get("found")),
        "NASA_NEOWISE_AllWISE": bool(wise.get("found")),
        "NASA_HEASARC_X_Gamma": bool(heasarc.get("found")),
        "NASA_TESS": bool(lc_data.get("available")),
        "MAST_Extra": mast.get("other_missions") or [],
    }

    if hypotheses:
        top_titles = ", ".join(h["title_tr"] for h in hypotheses[:2])
        summary_tr = f"{name}: Egzotik Puan {score}/100 ({pclass}) — {top_titles}."
    else:
        summary_tr = f"{name}: Egzotik Puan {score}/100 — 5 uydu arşivinde standart fizik davranışıyla uyumlu."

    report = {
        "target_key": tkey,
        "name": name,
        "tic_id": tic_id,
        "ra": round(float(ra), 6),
        "dec": round(float(dec), 6),
        "distance_pc": gaia.get("distance_pc"),
        "distance_ly": gaia.get("distance_ly"),
        "exotic_score": score,
        "primary_class": pclass,
        "hypotheses": hypotheses,
        "missions_hit": missions_hit,
        "gaia": gaia,
        "wise": wise,
        "heasarc": heasarc,
        "mast": mast,
        "lensing": lensing,
        "ts_anomalies": ts_anom,
        "vision": vision,
        "lc_plot": lc_plot,
        "summary_tr": summary_tr,
        "scanned_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = TARGETS_DIR / f"{tkey}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    upsert_target(report, str(out_path))
    upsert_live_cosmos_report(report, actor=actor)
    AGENT_LIVE.update_step(
        6, 6,
        "Egzotik Hipotez Sentezi & Kayıt",
        "cumulative_registry.json",
        "SQLite + Kümülatif Katalog",
        f"Sınıf: {pclass} · Puan: {score}/100 ({len(hypotheses)} hipotez)",
        emit_event=False,
    )
    AGENT_LIVE.finish_target(
        target_id=tkey,
        name=name,
        verdict_tr=pclass,
        score_label=f"Egzotik {score}/100",
        elapsed_sec=report["elapsed_sec"],
    )
    return report
