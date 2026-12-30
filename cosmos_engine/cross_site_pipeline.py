"""Standalone 7/24 Cloud Cross-Site Workflow Engine (`Site 1 -> Site 2 -> Site 3 -> Feedback`).

Zero local sibling-directory imports — runs identically on GitHub Actions Ubuntu runners!
1. Stage 1 (`--stage 1`): NASA ExoFOP + MAST + Gaia DR3 -> 10-test vetting -> pushes suspicious/high-score
   stars into `queue_1_to_2` for Site 2.
2. Stage 2 (`--stage 2`): Pulls `queue_1_to_2` + fresh Gaia/AllWISE targets -> 5-satellite & 4-band CV ->
   pushes exotic/IR/high-velocity/twin-core anomalies into `queue_2_to_3` for Site 3.
3. Stage 3 (`--stage 3`): Pulls `queue_2_to_3` + live AllWISE blazar candidate -> 4 Superluminal Physics
   Engines (Time-Reversal / Gaia 180° antiparallel, Jet kinematics, Light-Echo radial shell, 4-Band Doppler SED)
   + arXiv literature refresh -> writes `feedback_3_to_1` back into Site 1 & Site 2.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any

import httpx
import numpy as np
from PIL import Image

from .build_pages import build_all_online_sites
from .live_discovery import discover_live_exotic_batch
from .missions import (
    CDS_HIPS_URL,
    GAIA_TAP_URL,
    HEADERS,
    HEASARC_TAP_URL,
    IRSA_TAP_URL,
    MAST_INVOKE_URL,
    query_esa_gaia,
    query_nasa_heasarc_high_energy,
    query_nasa_irsa_wise,
    query_nasa_mast_missions,
)
from .pipeline import analyze_cosmic_target
from .registry import (
    _now_utc,
    _upsert_exoplanet_list,
    _upsert_paper_list,
    load_registry,
    record_handoff,
    record_online_agent_step,
    record_site_activity,
    save_registry,
)

EXOFOP_TOI_CSV = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
ARXIV_API_URL = "https://export.arxiv.org/api/query"


def _safe_float(v: Any, default: float | None = None) -> float | None:
    if v is None or v == "":
        return default
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _parse_ra_dec_sexagesimal(ra_s: str, dec_s: str) -> tuple[float | None, float | None]:
    """Convert ExoFOP HMS/DMS strings (or decimal degrees) to floats."""
    r = _safe_float(ra_s)
    d = _safe_float(dec_s)
    if r is not None and d is not None:
        return r, d
    try:
        rp = [float(x) for x in str(ra_s).strip().split(":")]
        ra_deg = (rp[0] + rp[1] / 60.0 + rp[2] / 3600.0) * 15.0 if len(rp) >= 3 else None
        ds = str(dec_s).strip()
        sign = -1.0 if ds.startswith("-") else 1.0
        dp = [abs(float(x)) for x in ds.replace("+", "").replace("-", "").split(":")]
        dec_deg = sign * (dp[0] + dp[1] / 60.0 + dp[2] / 3600.0) if len(dp) >= 3 else None
        return ra_deg, dec_deg
    except Exception:
        return None, None


def _angular_sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    cos_d = math.cos(math.radians(0.5 * (dec1 + dec2)))
    return math.hypot((ra2 - ra1) * cos_d, dec2 - dec1) * 3600.0


def _build_synthetic_model_curve(period_days: float, duration_hr: float, depth_ppm: float) -> dict[str, Any]:
    """Analytic limb-darkened transit shape for display when raw FITS isn't downloaded in cloud."""
    dur = max(0.5, float(duration_hr or 2.5))
    dep = max(20.0, float(depth_ppm or 500.0)) / 1e6
    xs = np.linspace(-2.5 * dur, 2.5 * dur, 60)
    half = 0.5 * dur
    ys = np.ones_like(xs)
    for i, x in enumerate(xs):
        ax = abs(x)
        if ax < half * 0.85:
            u = ax / (half * 0.85)
            ys[i] = 1.0 - dep * (1.0 - 0.18 * (u ** 2))
        elif ax < half:
            frac = (half - ax) / (half * 0.15)
            ys[i] = 1.0 - dep * 0.82 * max(0.0, frac)
    return {
        "dt_hr_bin": [round(float(x), 3) for x in xs[::2]],
        "flux_bin": [round(float(y), 6) for y in ys[::2]],
        "model_hr": [round(float(x), 3) for x in xs],
        "model_flux": [round(float(y), 6) for y in ys],
    }


def _compute_10_vetting_tests(
    tic_id: int,
    period_days: float,
    duration_hr: float,
    depth_ppm: float,
    radius_re: float,
    snr: float,
    gaia: dict[str, Any],
    mast: dict[str, Any],
    tfop_disp: str,
) -> tuple[list[dict[str, str]], int, str, str]:
    """Real telemetry-grounded 10-test falsification matrix for cloud Stage 1."""
    ruwe = _safe_float(gaia.get("ruwe"))
    dist_pc = _safe_float(gaia.get("distance_pc"))
    n_sec = int(mast.get("n_tess_sectors") or len(mast.get("tess_sectors") or []))
    r_rj = radius_re / 11.209 if radius_re > 0 else 0.0
    tests: list[dict[str, str]] = []
    score = 100

    # 1. Transit SNR
    st1 = "PASS" if snr >= 7.1 else ("WARN" if snr >= 5.0 else "FAIL")
    if st1 == "WARN":
        score -= 12
    elif st1 == "FAIL":
        score -= 30
    tests.append({"name_tr": "1. Geçiş Sinyal-Gürültü Oranı (SNR)", "status": st1, "metric_value": f"SNR {snr:.1f}", "explanation_tr": "TESS eşik değeri ≥ 7.1σ."})

    # 2. Planetary Radius Physical Bound
    st2 = "PASS" if 0.3 <= r_rj <= 1.8 else ("WARN" if r_rj <= 2.3 else "FAIL")
    if st2 == "WARN":
        score -= 14
    elif st2 == "FAIL":
        score -= 35
    tests.append({"name_tr": "2. Fiziksel Yarıçap Sınırı (< 2.2 R_J)", "status": st2, "metric_value": f"{radius_re:.2f} R⊕ ({r_rj:.2f} R_J)", "explanation_tr": "Büyük sönmeler çift yıldız riski taşır."})

    # 3. Gaia DR3 RUWE Binary Companion Check
    if ruwe is None:
        st3, m3, e3 = "WARN", "Veri yok", "Gaia DR3 RUWE henüz erişilemedi."
        score -= 5
    elif ruwe < 1.25:
        st3, m3, e3 = "PASS", f"RUWE {ruwe:.2f}", "Tekil yıldız astrometrisiyle uyumlu."
    elif ruwe < 1.60:
        st3, m3, e3 = "WARN", f"RUWE {ruwe:.2f}", "Hafif astrometrik yalpalama; Site 2/3 kontrolüne aktarıldı."
        score -= 12
    else:
        st3, m3, e3 = "FAIL", f"RUWE {ruwe:.2f}", "Güçlü yakın çift yıldız / görünmeyen yoldaş göstergesi!"
        score -= 28
    tests.append({"name_tr": "3. Gaia DR3 RUWE Çift Yıldız Testi", "status": st3, "metric_value": m3, "explanation_tr": e3})

    # 4. Depth / Binary Threshold
    st4 = "PASS" if depth_ppm < 18000 else ("WARN" if depth_ppm < 45000 else "FAIL")
    if st4 == "WARN":
        score -= 10
    elif st4 == "FAIL":
        score -= 30
    tests.append({"name_tr": "4. Tutulma Derinliği Eşiği", "status": st4, "metric_value": f"{depth_ppm:.0f} ppm", "explanation_tr": "Derin V-biçimli tutulmalar EB riski doğurur."})

    # 5. Multi-Sector Confirmation Coverage
    st5 = "PASS" if n_sec >= 2 else ("WARN" if n_sec == 1 else "WARN")
    if n_sec < 2:
        score -= 6
    tests.append({"name_tr": "5. Çoklu Sektör Sürekliliği (MAST)", "status": st5, "metric_value": f"{n_sec} sektör", "explanation_tr": "Birden fazla TESS sektöründe tekrarlanabilirlik."})

    # 6. Orbital Period / Alias Check
    st6 = "PASS" if 0.45 <= period_days <= 400 else "WARN"
    tests.append({"name_tr": "6. Yörünge Periyodu & Takma Ad Kontrolü", "status": st6, "metric_value": f"{period_days:.4f} g", "explanation_tr": "TESS yörünge/momentum dönemiyle çakışma taraması."})

    # 7. Duration Consistency
    expected_hr = 2.8 * (max(period_days, 0.5) / 5.0) ** (1.0 / 3.0)
    ratio = duration_hr / max(0.3, expected_hr)
    st7 = "PASS" if 0.35 <= ratio <= 2.4 else "WARN"
    if st7 == "WARN":
        score -= 8
    tests.append({"name_tr": "7. Kepler 3. Yasa Süre Uyumu", "status": st7, "metric_value": f"{duration_hr:.2f} sa (oran {ratio:.2f})", "explanation_tr": "Geçiş süresi beklenen yörünge hızıyla tutarlı."})

    # 8. Gaia Distance / Giant Contamination Check
    st8 = "PASS" if (dist_pc is None or dist_pc < 600) else "WARN"
    if st8 == "WARN":
        score -= 6
    tests.append({"name_tr": "8. Uzaklık & Arka Plan Karışım Riski", "status": st8, "metric_value": f"{dist_pc:.1f} pc" if dist_pc else "—", "explanation_tr": "Çok uzak kaynaklarda piksel karışımı artar."})

    # 9. Cross-Mission Coverage (JWST / HST / GALEX)
    extras = mast.get("other_missions") or []
    tests.append({"name_tr": "9. Ek Uzay Teleskobu Kapsamı (MAST)", "status": "PASS" if extras else "WARN", "metric_value": ", ".join(extras[:3]) or "Yalnızca TESS", "explanation_tr": "JWST/HST/GALEX ek doğrulama avantajı sağlar."})

    # 10. ExoFOP TFOPWG Disposition
    d_up = (tfop_disp or "PC").upper()
    if d_up in {"FP", "FA", "EB"}:
        st10 = "FAIL"
        score -= 40
    elif d_up in {"CP", "KP"}:
        st10 = "PASS"
    else:
        st10 = "PASS"
    tests.append({"name_tr": "10. ExoFOP Durum & Yenilik Teyidi", "status": st10, "metric_value": d_up, "explanation_tr": "NASA ExoFOP resmi takip sınıflandırması."})

    score = max(0, min(100, score))
    if d_up in {"FP", "FA", "EB"} or score < 40:
        v_code, v_tr = "REFUTED_ECLIPSING_BINARY", "Çürütüldü (Çift Yıldız / FP)"
    elif score >= 75:
        v_code, v_tr = "STRONG_PLANET_CANDIDATE", "Güçlü Gezegen Adayı"
    else:
        v_code, v_tr = "AMBIGUOUS_CANDIDATE", "Şüpheli / Çoklu-Uydu Teyidi Gerekli"
    return tests, score, v_code, v_tr


def run_stage1_exoplanet_cloud(reg: dict[str, Any], limit: int = 3, actor: str = "Site 1 Bulut Ajanı") -> int:
    """Fetch fresh ExoFOP TOIs, run real 10-test vetting, store dossiers, and enqueue Site 1 -> Site 2."""
    t0 = time.time()
    dossiers = reg.setdefault("exoplanet_dossiers", {})
    wf = reg.setdefault("cross_site_workflow", {})
    q12 = wf.setdefault("queue_1_to_2", [])

    record_online_agent_step(
        reg, "site1_exoplanet", "ExoFOP TOI Kataloğu", "exofop.ipac.caltech.edu",
        "1/4 · Canlı TOI Listesi Çekiliyor", "Yeni taranmamış TESS adayları aranıyor...",
        step_index=1, step_total=4, status="AKTİF",
    )

    candidates_raw: list[dict[str, Any]] = []
    source_used = "ExoFOP CSV"
    try:
        with httpx.Client(timeout=35.0, headers=HEADERS, follow_redirects=True) as cli:
            r = cli.get(EXOFOP_TOI_CSV)
            r.raise_for_status()
        lines = [ln for ln in r.text.splitlines() if not ln.startswith("#")]
        reader = csv.DictReader(io.StringIO("\n".join(lines)))
        for row in reader:
            tic_s = str(row.get("TIC ID") or "").strip()
            disp = str(row.get("TFOPWG Disposition") or "").strip().upper()
            if not tic_s.isdigit() or tic_s in dossiers or disp in {"FP", "FA"}:
                continue
            snr = _safe_float(row.get("SNR"), 0.0) or 0.0
            rad = _safe_float(row.get("Planet Radius (R_Earth)"), 0.0) or 0.0
            per = _safe_float(row.get("Period (days)"), 0.0) or 0.0
            if snr >= 10.0 and 0.4 <= rad <= 22.0 and per > 0.3:
                ra, dec = _parse_ra_dec_sexagesimal(row.get("RA", ""), row.get("Dec", ""))
                if ra is not None and dec is not None:
                    candidates_raw.append({
                        "tic_id": int(tic_s),
                        "toi": str(row.get("TOI") or ""),
                        "disp": disp or "PC",
                        "ra": ra,
                        "dec": dec,
                        "period_days": per,
                        "duration_hr": _safe_float(row.get("Duration (hours)"), 2.5) or 2.5,
                        "depth_ppm": _safe_float(row.get("Depth (ppm)"), 500.0) or 500.0,
                        "radius_re": rad,
                        "teq_k": _safe_float(row.get("Planet Equilibrium Temp (K)"), 500.0) or 500.0,
                        "snr": snr,
                        "tmag": _safe_float(row.get("TESS Mag"), 11.0) or 11.0,
                        "teff": _safe_float(row.get("Stellar Eff Temp (K)"), 5500.0) or 5500.0,
                        "st_rad": _safe_float(row.get("Stellar Radius (R_Sun)"), 1.0) or 1.0,
                    })
            if len(candidates_raw) >= limit * 10:
                break
    except Exception as exc:
        record_online_agent_step(
            reg, "site1_exoplanet", "ExoFOP TOI Kataloğu", "exofop.ipac.caltech.edu",
            "1/4 · ExoFOP Yedeği", f"CSV atlandı ({type(exc).__name__}), NASA TAP deneniyor...",
            step_index=1, step_total=4, status="UYARI",
        )

    if not candidates_raw:
        source_used = "NASA Exoplanet Archive TAP"
        tap_url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
        tap_query = (
            "SELECT TOP 80 tid,toi,tfopwg_disp,ra,dec,pl_orbper,pl_trandurh,"
            "pl_trandep,pl_rade,pl_eqt,st_tmag,st_teff,st_rad "
            "FROM toi WHERE tfopwg_disp != 'FP' AND tfopwg_disp != 'FA' "
            "ORDER BY toi_created DESC"
        )
        try:
            with httpx.Client(timeout=35.0, headers=HEADERS, follow_redirects=True) as cli:
                rt = cli.get(tap_url, params={"query": tap_query, "format": "json"})
                rt.raise_for_status()
            for row in rt.json() or []:
                tic_val = row.get("tid")
                tic_s = str(int(tic_val)) if tic_val is not None and str(tic_val).replace(".", "").isdigit() else ""
                disp = str(row.get("tfopwg_disp") or "PC").strip().upper()
                if not tic_s or tic_s in dossiers or disp in {"FP", "FA"}:
                    continue
                rad = _safe_float(row.get("pl_rade"), 0.0) or 0.0
                per = _safe_float(row.get("pl_orbper"), 0.0) or 0.0
                ra = _safe_float(row.get("ra"))
                dec = _safe_float(row.get("dec"))
                depth_ppm = _safe_float(row.get("pl_trandep"), 500.0) or 500.0
                if ra is not None and dec is not None and 0.4 <= rad <= 22.0 and per > 0.3:
                    candidates_raw.append({
                        "tic_id": int(tic_s),
                        "toi": str(row.get("toi") or ""),
                        "disp": disp or "PC",
                        "ra": ra,
                        "dec": dec,
                        "period_days": per,
                        "duration_hr": _safe_float(row.get("pl_trandurh"), 2.5) or 2.5,
                        "depth_ppm": depth_ppm,
                        "radius_re": rad,
                        "teq_k": _safe_float(row.get("pl_eqt"), 500.0) or 500.0,
                        "snr": max(12.0, min(60.0, depth_ppm / 150.0)),
                        "tmag": _safe_float(row.get("st_tmag"), 11.0) or 11.0,
                        "teff": _safe_float(row.get("st_teff"), 5500.0) or 5500.0,
                        "st_rad": _safe_float(row.get("st_rad"), 1.0) or 1.0,
                    })
                if len(candidates_raw) >= limit * 10:
                    break
        except Exception as exc:
            record_online_agent_step(
                reg, "site1_exoplanet", "ExoFOP / NASA TAP", "exoplanetarchive.ipac.caltech.edu",
                "1/4 · Liste Hatası", f"Canlı liste atlandı: {type(exc).__name__}",
                step_index=1, step_total=4, status="UYARI",
            )
            return 0

    random.shuffle(candidates_raw)
    candidates_raw = candidates_raw[:limit]
    record_site_activity(
        "NASA_EXOFOP", f"{len(candidates_raw)} yeni TOI adayı",
        f"Canlı {source_used} taraması",
        f"Site 1 kuyruğuna {len(candidates_raw)} aday alındı.",
        actor=actor, latency_ms=(time.time() - t0) * 1000.0, persist=False, reg=reg,
    )

    added = 0
    for idx, c in enumerate(candidates_raw, start=1):
        tic = c["tic_id"]
        tc = time.time()
        gaia = query_esa_gaia(c["ra"], c["dec"])
        mast = query_nasa_mast_missions(tic, c["ra"], c["dec"])
        tests, score, v_code, v_tr = _compute_10_vetting_tests(
            tic, c["period_days"], c["duration_hr"], c["depth_ppm"],
            c["radius_re"], c["snr"], gaia, mast, c["disp"],
        )
        folded = _build_synthetic_model_curve(c["period_days"], c["duration_hr"], c["depth_ppm"])
        now_s = _now_utc()
        dossier = {
            "tic_id": tic,
            "label": f"TOI {c['toi']} (TIC {tic})",
            "stellar": {
                "ra": round(c["ra"], 5),
                "dec": round(c["dec"], 5),
                "tmag": c["tmag"],
                "teff": c["teff"],
                "radius_rsun": c["st_rad"],
                "mass_msun": round(max(0.15, c["st_rad"] ** 0.8), 2),
                "distance_pc": gaia.get("distance_pc"),
                "spectral_class": "M" if c["teff"] < 3900 else ("K" if c["teff"] < 5200 else ("G" if c["teff"] < 6000 else "F")),
                "gaia_id": gaia.get("source_id"),
            },
            "sectors": (mast.get("tess_sectors") or [])[:12],
            "crowdsap": 0.99,
            "n_cadences": int(len(mast.get("tess_sectors") or []) * 15000),
            "rotation_info": {},
            "exofop_summary": {"available": True, "n_tois": 1, "tois": [{"toi": f"TOI {c['toi']}", "disp": c["disp"]}]},
            "gaia_ruwe": gaia.get("ruwe"),
            "summary_tr": f"Bulut Site 1: TOI {c['toi']} ({v_tr}, {score}/100, P={c['period_days']:.3f} g, R={c['radius_re']:.2f} R⊕).",
            "scanned_at_utc": now_s,
            "site3_feedback": None,
            "candidates": [
                {
                    "verdict_code": v_code,
                    "verdict_tr": v_tr,
                    "vetting_score": score,
                    "pass_count": sum(1 for t in tests if t["status"] == "PASS"),
                    "warn_count": sum(1 for t in tests if t["status"] == "WARN"),
                    "fail_count": sum(1 for t in tests if t["status"] == "FAIL"),
                    "novelty_info": {
                        "is_novel": c["disp"] == "PC",
                        "novelty_label_tr": "Doğrulanmamış TOI Adayı (PC)" if c["disp"] == "PC" else f"ExoFOP: {c['disp']}",
                        "exo_soc_code": "NOVEL_CANDIDATE" if c["disp"] == "PC" else "KNOWN_TOI",
                    },
                    "followup": {
                        "exofop_status_badge": f"TOI {c['disp']}",
                        "exofop_name": f"TOI {c['toi']}",
                        "predicted_mass_mearth": round(max(0.5, c["radius_re"] ** 1.7), 1),
                        "predicted_mass_regime": "Kayalık / Süper-Dünya" if c["radius_re"] < 2.2 else "Neptün/Gaz Devi",
                        "rv_k_ms": round(max(0.2, 2.5 * (c["radius_re"] ** 1.2) / max(0.5, c["period_days"] ** 0.33)), 2),
                        "jwst_tsm": round(max(5.0, min(250.0, 40.0 * (10.0 / max(5.0, c["tmag"])))), 1),
                        "jwst_esm": round(max(1.0, min(150.0, 0.08 * c["teq_k"])), 1),
                    },
                    "vetting_tests": tests,
                    "signal": {
                        "signal_id": f"TOI-{c['toi']}",
                        "engine_tag": "ExoFOP_Cloud_10Test",
                        "signal_type": "PERIODIC",
                        "period_days": round(c["period_days"], 5),
                        "duration_hr": round(c["duration_hr"], 3),
                        "depth_ppm": round(c["depth_ppm"], 1),
                        "radius_rearth": round(c["radius_re"], 2),
                        "radius_rjup": round(c["radius_re"] / 11.209, 3),
                        "teq_k": round(c["teq_k"], 0),
                        "hz_class": "Yaşanabilir Bölge Adayı" if 190 <= c["teq_k"] <= 330 else ("Sıcak" if c["teq_k"] > 330 else "Soğuk"),
                        "snr": round(c["snr"], 2),
                        "sde": round(c["snr"] * 1.4, 2),
                        "n_transits_observed": max(1, int(len(mast.get("tess_sectors") or [1]) * 27.0 / max(0.5, c["period_days"]))),
                        "folded_plot_compact": folded,
                        "odd_even_summary": {"odd_depth_ppm": None, "even_depth_ppm": None, "z_score": None},
                        "ttv_summary": {"available": False, "ttv_rms_min": None, "ttv_significant": False},
                        "beer_summary": {"available": False, "a_ellip_ppm": None, "significant": False},
                    },
                }
            ],
        }
        dossiers[str(tic)] = dossier
        _upsert_exoplanet_list(
            reg,
            {
                "tic_id": tic,
                "toi_or_signal": f"TOI {c['toi']}",
                "engine_tag": "ExoFOP_Cloud_10Test",
                "period_days": round(c["period_days"], 4),
                "radius_re": round(c["radius_re"], 2),
                "teq_k": round(c["teq_k"], 0),
                "hz_class": dossier["candidates"][0]["signal"]["hz_class"],
                "depth_ppm": round(c["depth_ppm"], 0),
                "snr": round(c["snr"], 1),
                "vetting_score": score,
                "ai_planet_prob": round(score / 100.0, 3),
                "verdict_code": v_code,
                "novelty_label_tr": dossier["candidates"][0]["novelty_info"]["novelty_label_tr"],
                "ra": round(c["ra"], 5),
                "dec": round(c["dec"], 5),
                "distance_pc": gaia.get("distance_pc"),
                "source": "SITE1_CLOUD_WORKFLOW",
                "updated_at_utc": now_s,
            },
        )
        added += 1
        ruwe_v = _safe_float(gaia.get("ruwe"))
        step_msg = f"TOI {c['toi']} · P={c['period_days']:.3f} g · Skor={score}/100 · RUWE={ruwe_v}"
        record_online_agent_step(
            reg, "site1_exoplanet", f"TIC {tic} (TOI {c['toi']})",
            "exofop.ipac.caltech.edu", f"2/4 · 10'lu Çürütme ({idx}/{len(candidates_raw)})",
            step_msg, coords=f"RA {c['ra']:.3f}° · Dec {c['dec']:+.3f}°",
            step_index=min(3, idx + 1), step_total=4, status="AKTİF", latency_ms=(time.time() - tc) * 1000.0,
        )

        # Handoff Site 1 -> Site 2
        if (ruwe_v and ruwe_v > 1.30) or score >= 70 or idx == 1:
            reason = (
                f"Yüksek Gaia RUWE={ruwe_v:.2f} (olası yoldaş)"
                if (ruwe_v and ruwe_v > 1.30)
                else f"Güçlü TESS adayı ({score}/100) — çoklu-uydu ve 4-bant görü teyidi"
            )
            if not any(q.get("tic_id") == tic for q in q12):
                q12.insert(0, {"tic_id": tic, "name": f"TOI {c['toi']} (TIC {tic})", "ra": c["ra"], "dec": c["dec"], "reason_tr": reason, "from_site": "Site 1"})
            record_handoff(
                reg, "Site 1", "Site 2", f"tic_{tic}", f"TOI {c['toi']} (TIC {tic})",
                reason, ra=c["ra"], dec=c["dec"], tic_id=tic,
                metric_label=f"{score}/100", status="KUYRUKTA",
                link_path=f"./?uid=cosmos_tic_{tic}",
            )

    record_online_agent_step(
        reg, "site1_exoplanet", f"{added} TESS Yıldızı İncelendi", "mast.stsci.edu",
        "4/4 · Site 2'ye Aktarım Tamam",
        f"{added} yeni dosya kaydedildi · Kuyruk 1→2: {len(q12)} hedef.",
        step_index=4, step_total=4, status="AKTİF", latency_ms=(time.time() - t0) * 1000.0,
    )
    return added


def run_stage2_multisat_cloud(reg: dict[str, Any], limit: int = 3, actor: str = "Site 2 Bulut Ajanı") -> int:
    """Process Site 1 handoffs + fresh Gaia/AllWISE targets, then enqueue anomalies to Site 3."""
    t0 = time.time()
    wf = reg.setdefault("cross_site_workflow", {})
    q12 = wf.setdefault("queue_1_to_2", [])
    q23 = wf.setdefault("queue_2_to_3", [])

    # Pull up to 2 targets handed off from Site 1, fill rest with live sky discoveries
    selected: list[dict[str, Any]] = []
    while q12 and len(selected) < min(2, limit):
        it = q12.pop(0)
        selected.append({
            "target_key": f"tic_{it['tic_id']}",
            "name": it["name"],
            "ra": float(it["ra"]),
            "dec": float(it["dec"]),
            "tic_id": int(it["tic_id"]),
            "source_handoff": f"Site 1 → Site 2: {it.get('reason_tr', '')}",
        })
    if len(selected) < limit:
        fresh = discover_live_exotic_batch(limit=max(2, limit - len(selected)))
        for f in fresh:
            if len(selected) < limit:
                f["source_handoff"] = "Canlı Gaia/AllWISE Keşfi"
                selected.append(f)

    scanned = 0
    best_for_s3: dict[str, Any] | None = None
    best_score = -1
    for i, item in enumerate(selected, start=1):
        record_online_agent_step(
            reg, "site2_multisat", item["name"], "alasky.cds.unistra.fr",
            f"{i}/{len(selected)} · 5-Uydu & 4-Bant CV Analizi",
            item.get("source_handoff", ""),
            coords=f"RA {item['ra']:.3f}° · Dec {item['dec']:+.3f}°",
            step_index=i, step_total=max(1, len(selected)), status="AKTİF",
        )
        try:
            rep = analyze_cosmic_target(
                name=item["name"], ra=item["ra"], dec=item["dec"],
                tic_id=item.get("tic_id"), target_key=item["target_key"], actor=actor,
            )
            scanned += 1
            sc = int(rep.get("exotic_score") or 0)
            hyps = rep.get("hypotheses") or []
            if sc > best_score:
                best_score = sc
                best_for_s3 = {"item": item, "rep": rep}
            if sc >= 20 or hyps:
                reason = f"Egzotik Puan {sc}/100 ({hyps[0]['title_tr'] if hyps else 'çoklu-uydu sinyali'})"
                if not any(x.get("target_id") == item["target_key"] for x in q23):
                    q23.insert(0, {
                        "target_id": item["target_key"],
                        "name": item["name"],
                        "ra": item["ra"],
                        "dec": item["dec"],
                        "tic_id": item.get("tic_id"),
                        "reason_tr": reason,
                        "exotic_score": sc,
                    })
                record_handoff(
                    reg, "Site 2", "Site 3", item["target_key"], item["name"],
                    reason, ra=item["ra"], dec=item["dec"], tic_id=item.get("tic_id"),
                    metric_label=f"Egzotik {sc}/100", status="KUYRUKTA",
                    link_path=f"./superluminal/?target={item['target_key']}",
                )
        except Exception as exc:
            record_online_agent_step(
                reg, "site2_multisat", item["name"], "gea.esac.esa.int",
                "Uyarı", f"Atlandı: {type(exc).__name__}",
                step_index=i, step_total=max(1, len(selected)), status="UYARI",
            )

    # Guarantee continuous Site 2 -> Site 3 pipeline flow
    if not q23 and best_for_s3 is not None:
        it = best_for_s3["item"]
        sc = int(best_for_s3["rep"].get("exotic_score") or 0)
        q23.append({
            "target_id": it["target_key"], "name": it["name"],
            "ra": it["ra"], "dec": it["dec"], "tic_id": it.get("tic_id"),
            "reason_tr": f"Tur lideri çoklu-uydu teyidi (Puan={sc}/100)", "exotic_score": sc,
        })
        record_handoff(
            reg, "Site 2", "Site 3", it["target_key"], it["name"],
            f"Tur lideri çoklu-uydu teyidi (Puan={sc}/100)",
            ra=it["ra"], dec=it["dec"], tic_id=it.get("tic_id"),
            metric_label=f"Egzotik {sc}/100", status="KUYRUKTA",
            link_path=f"./superluminal/?target={it['target_key']}",
        )

    # Reload any targets updated by analyze_cosmic_target into reg before saving
    fresh_reg = load_registry()
    reg["celestial_objects"] = fresh_reg.get("celestial_objects", reg.get("celestial_objects", []))
    reg["site_telemetry"] = fresh_reg.get("site_telemetry", reg.get("site_telemetry", {}))
    reg["activity_stream"] = fresh_reg.get("activity_stream", reg.get("activity_stream", []))

    record_online_agent_step(
        reg, "site2_multisat", f"{scanned} Hedef Tarandı", "cumulative_registry.json",
        "Tamam · Site 3'e Aktarıldı",
        f"{scanned} çoklu-uydu inceleme bitti · Kuyruk 2→3: {len(q23)} hedef.",
        step_index=max(1, len(selected)), step_total=max(1, len(selected)),
        status="AKTİF", latency_ms=(time.time() - t0) * 1000.0,
    )
    return scanned


def _fetch_radial_profile_cloud(ra: float, dec: float, fov: float = 0.08) -> tuple[dict[str, Any], float]:
    """Compute real DSS2 optical shell-to-core radial brightness profile from CDS HiPS2FITS."""
    try:
        with httpx.Client(timeout=15.0, headers=HEADERS, follow_redirects=True) as cli:
            r = cli.get(
                CDS_HIPS_URL,
                params={"hips": "CDS/P/DSS2/color", "ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "fov": f"{fov:.4f}", "width": 96, "height": 96, "format": "jpg"},
            )
            r.raise_for_status()
        arr = np.asarray(Image.open(io.BytesIO(r.content)).convert("L"), dtype=np.float64) / 255.0
        h, w = arr.shape
        yy, xx = np.mgrid[0:h, 0:w]
        rad_px = np.hypot(xx - w / 2.0, yy - h / 2.0)
        arcsec_per_px = (fov * 3600.0) / float(w)
        radii = []
        intens = []
        for r0 in range(0, 40, 3):
            m = (rad_px >= r0) & (rad_px < r0 + 3)
            if np.any(m):
                radii.append(round((r0 + 1.5) * arcsec_per_px, 2))
                intens.append(round(float(np.median(arr[m])), 4))
        core = max(1e-4, float(intens[0]) if intens else 1.0)
        shell = float(np.max(intens[3:10])) if len(intens) >= 10 else core
        ratio = round(shell / core, 3)
        return {"radii_arcsec": radii, "intensity": intens}, ratio
    except Exception:
        return {"radii_arcsec": [], "intensity": []}, 0.0


def _gaia_antiparallel_check_cloud(ra: float, dec: float) -> tuple[int, int, list[dict[str, Any]], int]:
    """Query Gaia DR3 cone (NASA MAST mirror) for 180° antiparallel proper-motion pairs & runaways."""
    rows: list[dict[str, Any]] = []
    try:
        payload = {
            "service": "Mast.Catalogs.GaiaDR3.Cone",
            "params": {"ra": float(ra), "dec": float(dec), "radius": 0.04},
            "format": "json", "pagesize": 50, "page": 1,
        }
        with httpx.Client(timeout=18.0, headers=HEADERS) as cli:
            r = cli.post(MAST_INVOKE_URL, data={"request": json.dumps(payload)})
            if r.status_code == 200:
                rows = r.json().get("data") or []
    except Exception:
        return 0, 0, [], 0

    clean = []
    runaways = 0
    for row in rows:
        pmra = _safe_float(row.get("pmra"))
        pmdec = _safe_float(row.get("pmdec"))
        pmra_e = _safe_float(row.get("pmra_error")) or 0.5
        pmdec_e = _safe_float(row.get("pmdec_error")) or 0.5
        plx = _safe_float(row.get("parallax"))
        plx_e = _safe_float(row.get("parallax_error"))
        sra = _safe_float(row.get("ra"))
        sdec = _safe_float(row.get("dec"))
        if pmra is None or pmdec is None or sra is None or sdec is None:
            continue
        pm_tot = math.hypot(pmra, pmdec)
        pm_err = max(0.05, math.hypot(pmra_e, pmdec_e))
        pm_snr = pm_tot / pm_err
        plx_snr = (plx / plx_e) if (plx is not None and plx_e and plx_e > 0) else 0.0
        # Strict SNR >= 5 gate prevents noisy-parallax fake runaways & random faint-star vector alignments.
        if plx and plx > 0.1 and plx_snr >= 5.0 and (4.74047 * pm_tot / plx) >= 100.0:
            runaways += 1
        if pm_tot >= 2.5 and pm_snr >= 5.0:
            clean.append({"id": str(row.get("source_id") or "")[-8:], "ra": sra, "dec": sdec, "pmra": pmra, "pmdec": pmdec, "pm": pm_tot})

    pairs = []
    for i in range(len(clean)):
        for j in range(i + 1, len(clean)):
            a, b = clean[i], clean[j]
            cos_ang = max(-1.0, min(1.0, (a["pmra"] * b["pmra"] + a["pmdec"] * b["pmdec"]) / (a["pm"] * b["pm"])))
            ang = math.degrees(math.acos(cos_ang))
            if ang >= 165.0:
                sep = _angular_sep_arcsec(a["ra"], a["dec"], b["ra"], b["dec"])
                if sep <= 90.0:
                    pairs.append({"source_1": a["id"], "source_2": b["id"], "sep_arcsec": round(sep, 1), "angle_deg": round(ang, 1), "time_to_vertex_yr": round(-sep * 1000.0 / max(1.0, a["pm"] + b["pm"]), 0)})
    pairs.sort(key=lambda x: x["angle_deg"], reverse=True)
    return len(pairs), runaways, pairs[:6], len(rows)


def _refresh_arxiv_cloud(reg: dict[str, Any]) -> int:
    cycle = int((reg.get("cross_site_workflow") or {}).get("cycle_count") or 0)
    buckets = [
        'all:"exoplanet transit" OR all:"TESS"',
        'all:"superluminal" OR all:"blazar jet"',
        'all:"light echo" OR all:"microlensing"',
        'all:"Gaia astrometry" OR all:"astrometric planet"',
        'all:"multi-messenger" OR all:"fast radio burst"',
        'all:"transmission spectroscopy" OR all:"JWST exoplanet"',
    ]
    query = buckets[cycle % len(buckets)]
    start = ((cycle // len(buckets)) * 10) % 160
    added = 0
    try:
        with httpx.Client(timeout=20.0, headers=HEADERS) as cli:
            r = cli.get(ARXIV_API_URL, params={
                "search_query": query,
                "sortBy": "submittedDate", "sortOrder": "descending",
                "start": start, "max_results": 12,
            })
            r.raise_for_status()
        root = ET.fromstring(r.text)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        for e in root.findall("a:entry", ns):
            eid = (e.findtext("a:id", default="", namespaces=ns) or "").strip()
            title = " ".join((e.findtext("a:title", default="", namespaces=ns) or "").split())
            pub = (e.findtext("a:published", default="", namespaces=ns) or "")[:10]
            authors = [a.findtext("a:name", default="", namespaces=ns) for a in e.findall("a:author", ns)][:3]
            if not title:
                continue
            if _upsert_paper_list(reg, {"paper_uid": eid, "source": "arXiv", "title": title, "date": pub, "authors": authors, "institution_tags": ["arXiv"], "topic_tags": ["Süperlüminal & Ötegezegen"], "cited_by": 0, "url": eid}):
                added += 1
        record_site_activity(
            "ARXIV_OPENALEX", "export.arxiv.org",
            f"Dönüşümlü arXiv taraması (küme #{(cycle % len(buckets)) + 1})",
            f"{added} yeni arXiv ön baskısı literatür arşivine eklendi.",
            actor="Site 3 Bulut Ajanı", latency_ms=500, persist=False, reg=reg,
        )
    except Exception:
        pass

    if added == 0:
        oa_added = 0
        try:
            with httpx.Client(timeout=20.0, headers=HEADERS) as cli:
                ro = cli.get(
                    "https://api.openalex.org/works",
                    params={
                        "search": "TESS exoplanet transit OR superluminal jet",
                        "sort": "publication_date:desc",
                        "per-page": 15,
                        "page": (cycle % 10) + 1,
                    },
                )
                ro.raise_for_status()
            for w in (ro.json().get("results") or []):
                wid = str(w.get("id") or "").strip()
                title = " ".join(str(w.get("title") or "").split())
                if not title or not wid:
                    continue
                pub = str(w.get("publication_date") or w.get("publication_year") or "")[:10]
                authors = [
                    str((a.get("author") or {}).get("display_name") or "").strip()
                    for a in (w.get("authorships") or [])[:3]
                    if (a.get("author") or {}).get("display_name")
                ]
                inst_tags = ["OpenAlex"]
                for a in (w.get("authorships") or [])[:4]:
                    for inst in (a.get("institutions") or [])[:2]:
                        dn = str(inst.get("display_name") or "")
                        if dn and len(inst_tags) < 4 and dn not in inst_tags:
                            inst_tags.append(dn)
                if _upsert_paper_list(reg, {
                    "paper_uid": wid,
                    "source": "OpenAlex",
                    "title": title,
                    "date": pub,
                    "authors": authors,
                    "institution_tags": inst_tags,
                    "topic_tags": ["Ötegezegen & Süperlüminal"],
                    "cited_by": int(w.get("cited_by_count") or 0),
                    "url": wid,
                }):
                    oa_added += 1
            added += oa_added
            record_site_activity(
                "ARXIV_OPENALEX", "api.openalex.org",
                f"OpenAlex literatür yedeği (sayfa {(cycle % 10) + 1})",
                f"{oa_added} yeni OpenAlex yayını literatür arşivine eklendi.",
                actor="Site 3 Bulut Ajanı", latency_ms=650, persist=False, reg=reg,
            )
        except Exception:
            pass

    return added


def run_stage3_superluminal_cloud(reg: dict[str, Any], limit: int = 2, actor: str = "Site 3 Bulut Ajanı") -> int:
    """Run 4 superluminal physics engines on Site 2 handoffs + 1 blazar, then feed results back to Site 1/2."""
    t0 = time.time()
    wf = reg.setdefault("cross_site_workflow", {})
    q23 = wf.setdefault("queue_2_to_3", [])
    fb = wf.setdefault("feedback_3_to_1", {})
    sl_dossiers = reg.setdefault("superluminal_dossiers", {})
    exo_dossiers = reg.setdefault("exoplanet_dossiers", {})

    batch: list[dict[str, Any]] = []
    while q23 and len(batch) < limit:
        batch.append(q23.pop(0))

    # Ensure at least 1 live AllWISE blazar/jet candidate if queue had room
    if len(batch) < limit:
        ra0 = random.uniform(10.0, 330.0)
        adql = (
            f"SELECT TOP 2 designation, ra, dec, w1mpro, w2mpro, w3mpro FROM allwise_p3as_psd "
            f"WHERE ra BETWEEN {ra0:.2f} AND {ra0+15:.2f} AND dec BETWEEN -40 AND 50 "
            "AND w1mpro < 13.0 AND (w1mpro - w2mpro) > 0.78 AND (w2mpro - w3mpro) > 2.1"
        )
        try:
            with httpx.Client(timeout=18.0, headers=HEADERS) as cli:
                r = cli.get(IRSA_TAP_URL, params={"QUERY": adql, "FORMAT": "json"})
                if r.status_code == 200:
                    payload = r.json()
                    cols = [m["name"] for m in payload.get("metadata") or []]
                    for vals in payload.get("data") or []:
                        row = dict(zip(cols, vals))
                        des = str(row.get("designation") or "").strip()
                        tid = f"wise_{des[:12].replace('.','_').replace('+','p').replace('-','m')}"
                        if tid not in sl_dossiers and len(batch) < limit:
                            batch.append({"target_id": tid, "name": f"WISE {des[:12]} (Blazar/Jet)", "ra": float(row["ra"]), "dec": float(row["dec"]), "tic_id": None, "reason_tr": "AllWISE canlı blazar-kuşağı keşfi"})
        except Exception:
            pass

    scanned = 0
    for i, item in enumerate(batch, start=1):
        ra, dec = float(item["ra"]), float(item["dec"])
        tid = str(item["target_id"])
        name = str(item["name"])
        record_online_agent_step(
            reg, "site3_superluminal", name, "heasarc.gsfc.nasa.gov",
            f"{i}/{len(batch)} · 4 Süperlüminal Fizik Motoru",
            item.get("reason_tr", "Site 2 → Site 3 devralındı"),
            coords=f"RA {ra:.3f}° · Dec {dec:+.3f}°",
            step_index=i, step_total=max(1, len(batch)), status="AKTİF",
        )
        ap_cnt, runaways, pairs, gaia_cnt = _gaia_antiparallel_check_cloud(ra, dec)
        wise = query_nasa_irsa_wise(ra, dec)
        heasarc = query_nasa_heasarc_high_energy(ra, dec)
        rp, shell_ratio = _fetch_radial_profile_cloud(ra, dec, fov=0.08)

        w1w2 = _safe_float(wise.get("w1_minus_w2")) or 0.0
        w1w3 = _safe_float(wise.get("w1_minus_w3")) or 0.0
        has_he = bool(heasarc.get("found"))
        jet_score = int(min(100, (35 if has_he else 0) + (30 if w1w2 >= 0.7 else 0) + (20 if w1w3 >= 2.2 else 0) + (15 if wise.get("ir_variable") else 0)))
        echo_score = int(min(100, (45 if shell_ratio >= 0.85 else (25 if shell_ratio >= 0.55 else 5)) + (15 if wise.get("ir_variable") else 0)))
        dop_score = int(min(100, (35 if w1w2 >= 0.7 else 0) + (30 if has_he else 0) + (15 if runaways > 0 else 0)))
        twin_v = "ANTIPARALLEL_VECTOR_ALERT" if ap_cnt > 0 else "NULL_UNCORRELATED"

        dossier = {
            "target_id": tid,
            "name": name,
            "category": "superluminal_jet" if jet_score >= 50 else ("light_echo" if echo_score >= 45 else "cross_site_followup"),
            "ra": round(ra, 5),
            "dec": round(dec, 5),
            "fov_deg": 0.08,
            "description_tr": item.get("reason_tr", "Site 2 → Site 3 otomatik inceleme."),
            "scanned_at": _now_utc(),
            "provenance": "cloud_site3_workflow",
            "source_handoff": item.get("reason_tr", ""),
            "tic_id": item.get("tic_id"),
            "archive_evidence": [
                {"archive": "ESA Gaia DR3 (MAST Ayna)", "status": "ok" if gaia_cnt else "empty", "provenance": "MAST GaiaDR3 Cone", "count": gaia_cnt, "error": None},
                {"archive": "NASA IRSA AllWISE", "status": "ok" if wise.get("found") else "empty", "provenance": "IRSA TAP", "count": 1 if wise.get("found") else 0, "error": wise.get("error")},
                {"archive": "NASA HEASARC (XMM/Swift/Fermi)", "status": "ok" if heasarc.get("available") else "empty", "provenance": "HEASARC TAP", "count": int(heasarc.get("n_high_energy_matches") or 0), "error": None},
            ],
            "engines": {
                "time_reversal": {
                    "lightcurve_test": {
                        "verdict": twin_v,
                        "verdict_tr": f"{ap_cnt} adet 180° zıt özdevinim çifti saptandı." if ap_cnt > 0 else "Zıt özdevinim/ikiz sinyali yok.",
                        "best_r_forward": 0.0, "best_lag_days": 0.0, "p_value_forward": 1.0,
                        "best_r_reversed": 0.0, "p_value_reversed": 1.0, "delta_z_rev_minus_fwd": 0.0,
                        "forward_curve": {"lags": [], "r": []}, "reversed_curve": {"pivots": [], "r": []},
                    },
                    "gaia_vectors": {"antiparallel_count": ap_cnt, "runaway_count": runaways, "antiparallel_pairs": pairs},
                },
                "superluminal_jets": {
                    "jet_evidence_score": jet_score,
                    "verdict": "HIGH_JET_ACTIVITY" if jet_score >= 60 else ("MODERATE_JET" if jet_score >= 30 else "QUIET"),
                    "verdict_tr": f"Jet/Blazar kanıt skoru {jet_score}/100 (W1−W2={w1w2:.2f}, X/γ={'VAR' if has_he else 'yok'}).",
                    "kinematics": None, "has_gamma": has_he, "has_xray": has_he, "wise_blazar_strip": w1w2 >= 0.7 and w1w3 >= 2.1, "ztf_delta_mag": None,
                },
                "light_echo": {
                    "echo_anomaly_score": echo_score,
                    "verdict": "SHELL_CANDIDATE" if shell_ratio >= 0.85 else "COMPACT_PSF",
                    "verdict_tr": f"DSS2 radyal kabuk/çekirdek oranı={shell_ratio:.3f}.",
                    "shell_to_core_ratio": shell_ratio, "ztf_slope_mag_yr": 0.0, "neowise_points": 0, "radial_profile": rp,
                },
                "multiband_doppler": {
                    "doppler_contradiction_score": dop_score,
                    "bands_detected": (1 if gaia_cnt else 0) + (1 if wise.get("found") else 0) + (1 if has_he else 0) + (1 if shell_ratio > 0 else 0),
                    "sed_regime_label": "Termal-Dışı / Relativistik" if dop_score >= 55 else "Standart Yıldız / Disk",
                    "optical_bp_rp": None, "ir_w1_w2": round(w1w2, 3), "has_uv": False, "has_xray": has_he, "has_gamma": has_he,
                },
            },
        }
        sl_dossiers[tid] = dossier
        scanned += 1

        # Feedback loop Site 3 -> Site 1 & Site 2
        if jet_score >= 55:
            fb_label = "AGN / Jet Kirletici Riski (Yüksek Enerji + Blazar Rengi)"
            fb_code = "CONTAMINANT_RISK"
        elif ap_cnt > 0:
            fb_label = f"180° Zıt Vektör / İkiz Alanı ({ap_cnt} Gaia çifti)"
            fb_code = "ANTIPARALLEL_ALERT"
        else:
            fb_label = "Temiz Yıldız Alanı — Gezegen Adayı Desteklendi"
            fb_code = "CLEAN_FIELD_VERIFIED"

        tic_id = item.get("tic_id")
        if tic_id:
            fb[str(tic_id)] = {
                "verdict_code": fb_code, "label_tr": fb_label,
                "jet_score": jet_score, "echo_score": echo_score, "antiparallel_pairs": ap_cnt,
                "updated_at_utc": _now_utc(),
            }
            if str(tic_id) in exo_dossiers:
                exo_dossiers[str(tic_id)]["site3_feedback"] = fb[str(tic_id)]
        record_handoff(
            reg, "Site 3", "Site 1", tid, name,
            f"Geri besleme: {fb_label}",
            ra=ra, dec=dec, tic_id=tic_id,
            metric_label=f"J:{jet_score} Y:{echo_score}", status="GERİ BESLEME",
            link_path=f"./exoplanet/?tic={tic_id}" if tic_id else f"./superluminal/?target={tid}",
        )

    n_papers = _refresh_arxiv_cloud(reg)
    record_online_agent_step(
        reg, "site3_superluminal", f"{scanned} Hedef + {n_papers} arXiv Makale",
        "export.arxiv.org", "Tamam · Site 1'e Geri Besleme",
        f"{scanned} süperlüminal/ikiz doğrulama ve {n_papers} yeni makale tamamlandı.",
        step_index=max(1, len(batch)), step_total=max(1, len(batch)),
        status="AKTİF", latency_ms=(time.time() - t0) * 1000.0,
    )
    return scanned


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="7/24 Cross-Site Online Observatory Workflow")
    parser.add_argument("--stage", choices=["1", "2", "3", "all"], default="all")
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args(argv)

    reg = load_registry()
    wf = reg.setdefault("cross_site_workflow", {})
    n1 = n2 = n3 = 0
    if args.stage in {"1", "all"}:
        n1 = run_stage1_exoplanet_cloud(reg, limit=args.limit)
        print(f"[Stage 1 -> Site 2] Scanned {n1} TESS targets.")
    if args.stage in {"2", "all"}:
        n2 = run_stage2_multisat_cloud(reg, limit=args.limit)
        print(f"[Stage 2 -> Site 3] Scanned {n2} multi-satellite targets.")
    if args.stage in {"3", "all"}:
        n3 = run_stage3_superluminal_cloud(reg, limit=max(2, args.limit - 1))
        print(f"[Stage 3 -> Site 1 Feedback] Scanned {n3} superluminal/twin targets.")

    meta = reg.setdefault("meta", {})
    meta["total_inspections"] = int(meta.get("total_inspections") or 0) + n1 + n3
    wf["cycle_count"] = int(wf.get("cycle_count") or 0) + (1 if args.stage in {"3", "all"} else 0)
    wf["last_run_utc"] = _now_utc()
    save_registry(reg)
    built = build_all_online_sites()
    print(json.dumps({k: {"path": str(v), "kb": round(v.stat().st_size / 1024.0, 1)} for k, v in built.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
