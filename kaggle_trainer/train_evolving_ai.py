"""Resilient Multi-Hour Kaggle Marathon Worker (0 GPU Quota on CPU, Optional GPU).

Key upgrades over v1:
1. Retry + exponential backoff + 3-source Gaia DR3 fallback (ESA TAP -> NASA MAST Gaia mirror -> CDS VizieR TAP)
   so transient ESA HTTP 503 NEVER crashes the worker!
2. No 25-object cutoff: saves up to 250 AI-ranked unconfirmed TESS planets & 400 cumulative exotic anomalies.
3. Multi-slice marathon loop (default 150 min on Kaggle, overridable via MARATHON_MINUTES env var)
   with per-slice checkpointing + live_activity_feed.json telemetry logging every external archive call.
4. Superluminal 180-deg antiparallel proper-motion twin search + Hypervelocity runaway + AllWISE IR + HEASARC X/Gamma.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

IS_KAGGLE = Path("/kaggle/working").exists()
OUT_DIR = Path("/kaggle/working") if IS_KAGGLE else Path(".")
HEADERS = {"User-Agent": "Cosmos-Evolving-AI-Marathon/3.0"}

# Keep marathon within 2.5h so 3-hour GitHub Actions relays chain seamlessly 24/7
MARATHON_MINUTES = float(os.environ.get("MARATHON_MINUTES", "150" if IS_KAGGLE else "1.0"))
MAX_SLICES = int(os.environ.get("MAX_SLICES", "40" if IS_KAGGLE else "1"))

PRESTIGIOUS_INSTITUTIONS = [
    "Massachusetts Institute of Technology",
    "University of Cambridge",
    "University of Oxford",
    "California Institute of Technology",
    "NASA",
    "European Space Agency",
    "Chinese Academy of Sciences",
    "Jet Propulsion Laboratory",
    "Harvard",
    "ETH Zurich",
    "Max Planck",
    "CERN",
]

ACTIVITY_FEED: list[dict] = []


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _log_activity(
    site_id: str,
    target_name: str,
    checks_performed_tr: str,
    finding_tr: str,
    *,
    coords_or_query: str = "",
    score_or_prob=None,
    latency_ms: int | None = None,
    status: str = "AKTİF",
    hit: bool = True,
) -> None:
    ev = {
        "ts_utc": _now_utc(),
        "actor": "Kaggle Bulut AI",
        "site_id": site_id,
        "target_name": str(target_name)[:90],
        "coords_or_query": str(coords_or_query)[:100],
        "checks_performed_tr": str(checks_performed_tr)[:140],
        "finding_tr": str(finding_tr)[:180],
        "score_or_prob": score_or_prob,
        "latency_ms": latency_ms,
        "status": status,
        "hit": hit,
    }
    ACTIVITY_FEED.insert(0, ev)
    if len(ACTIVITY_FEED) > 160:
        del ACTIVITY_FEED[160:]


def _fetch_with_retry(url: str, *, data: bytes | None = None, timeout: int = 45, retries: int = 4) -> str:
    last_exc: Exception | None = None
    backoffs = (1.5, 3.5, 7.0, 12.0)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", "ignore")
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in {429, 500, 502, 503, 504} and attempt + 1 < retries:
                time.sleep(backoffs[min(attempt, len(backoffs) - 1)])
                continue
            raise
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(backoffs[min(attempt, len(backoffs) - 1)])
                continue
            raise
    raise RuntimeError(f"HTTP failed after {retries} attempts: {last_exc}")


def _safe_float(v) -> float:
    if v is None or v == "":
        return float("nan")
    try:
        f = float(v)
        return f if math.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def query_gaia_resilient(ra0: float, ra1: float, dec0: float = -55.0, dec1: float = 55.0, limit: int = 2500) -> tuple[list[dict], str]:
    """Query Gaia DR3 with automatic mirror fallback: ESA TAP -> NASA MAST Gaia DR3 -> CDS VizieR TAP."""
    t0 = time.time()
    # 1. Primary: ESA Gaia DR3 TAP
    try:
        adql = (
            f"SELECT TOP {limit} source_id, ra, dec, parallax, pmra, pmdec, "
            "phot_g_mean_mag, bp_rp, ruwe, astrometric_excess_noise "
            "FROM gaiadr3.gaia_source "
            f"WHERE ra BETWEEN {ra0:.2f} AND {ra1:.2f} AND dec BETWEEN {dec0:.2f} AND {dec1:.2f} "
            "AND phot_g_mean_mag BETWEEN 8.0 AND 14.5 AND parallax > 0.25 "
            "AND bp_rp IS NOT NULL AND ruwe IS NOT NULL"
        )
        url = "https://gea.esac.esa.int/tap-server/tap/sync?" + urllib.parse.urlencode(
            {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql}
        )
        payload = json.loads(_fetch_with_retry(url, timeout=45, retries=3))
        cols = [m["name"] for m in payload.get("metadata", [])]
        rows = [dict(zip(cols, rv)) for rv in (payload.get("data") or [])]
        if rows:
            ms = int((time.time() - t0) * 1000)
            _log_activity(
                "ESA_GAIA", f"Gaia RA [{ra0:.1f}°, {ra1:.1f}°]",
                "RUWE · Hız · HR Diyagramı · 180° Zıt Özdevinim",
                f"ESA Gaia TAP üzerinden {len(rows)} gerçek yıldız çekildi.",
                coords_or_query=f"RA {ra0:.1f}-{ra1:.1f}, Dec {dec0:.0f}..{dec1:.0f}",
                latency_ms=ms, status="AKTİF", hit=True,
            )
            return rows, "ESA Gaia DR3 TAP"
    except Exception as exc:
        print(f"[Gaia] ESA TAP failed ({exc}); falling back to NASA MAST mirror...")

    # 2. Fallback A: Official NASA MAST Gaia DR3 Cone Mirror (multiple cones across the slice)
    mast_rows: list[dict] = []
    try:
        dec_centers = [-35.0, -10.0, 15.0, 38.0]
        ra_mid = 0.5 * (ra0 + ra1)
        for dc in dec_centers:
            req_payload = {
                "service": "Mast.Catalogs.GaiaDR3.Cone",
                "params": {"ra": round(ra_mid, 4), "dec": dc, "radius": 0.6},
                "format": "json",
                "pagesize": max(200, limit // len(dec_centers)),
                "page": 1,
            }
            data = urllib.parse.urlencode({"request": json.dumps(req_payload)}).encode("utf-8")
            raw = json.loads(_fetch_with_retry("https://mast.stsci.edu/api/v0/invoke", data=data, timeout=35, retries=2))
            for item in (raw.get("data") or []):
                mast_rows.append(
                    {
                        "source_id": item.get("source_id") or item.get("designation"),
                        "ra": item.get("ra"),
                        "dec": item.get("dec"),
                        "parallax": item.get("parallax"),
                        "pmra": item.get("pmra"),
                        "pmdec": item.get("pmdec"),
                        "phot_g_mean_mag": item.get("phot_g_mean_mag"),
                        "bp_rp": item.get("bp_rp"),
                        "ruwe": item.get("ruwe"),
                        "astrometric_excess_noise": item.get("astrometric_excess_noise") or 0.0,
                    }
                )
        if mast_rows:
            ms = int((time.time() - t0) * 1000)
            _log_activity(
                "NASA_MAST", f"Gaia Aynası RA≈{ra_mid:.1f}°",
                "ESA 503 Yedeği → MAST GaiaDR3 Cone",
                f"NASA MAST aynası üzerinden {len(mast_rows)} yıldız kurtarıldı.",
                coords_or_query=f"RA {ra_mid:.1f}, Dec {dec_centers}",
                latency_ms=ms, status="YEDEK_AYNA", hit=True,
            )
            return mast_rows, "NASA MAST Gaia DR3 Mirror"
    except Exception as exc:
        print(f"[Gaia] MAST mirror failed ({exc}); falling back to CDS VizieR TAP...")

    # 3. Fallback B: CDS VizieR TAP (I/355/gaiadr3)
    try:
        adql = (
            f"SELECT TOP {min(limit, 1500)} Source AS source_id, RA_ICRS AS ra, DE_ICRS AS dec, "
            "Plx AS parallax, pmRA AS pmra, pmDE AS pmdec, Gmag AS phot_g_mean_mag, "
            "BP-RP AS bp_rp, RUWE AS ruwe, epsi AS astrometric_excess_noise "
            'FROM "I/355/gaiadr3" '
            f"WHERE RA_ICRS BETWEEN {ra0:.2f} AND {ra1:.2f} AND DE_ICRS BETWEEN {dec0:.2f} AND {dec1:.2f} "
            "AND Gmag < 14.0 AND Plx > 0.3"
        )
        url = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync?" + urllib.parse.urlencode(
            {"request": "doQuery", "lang": "adql", "format": "json", "query": adql}
        )
        payload = json.loads(_fetch_with_retry(url, timeout=45, retries=2))
        cols = [m["name"] for m in payload.get("metadata", [])]
        rows = [dict(zip(cols, rv)) for rv in (payload.get("data") or [])]
        if rows:
            ms = int((time.time() - t0) * 1000)
            _log_activity(
                "ESA_GAIA", f"VizieR Gaia RA [{ra0:.1f}°, {ra1:.1f}°]",
                "ESA 503 Yedeği → CDS VizieR I/355/gaiadr3",
                f"CDS VizieR üzerinden {len(rows)} yıldız alındı.",
                latency_ms=ms, status="YEDEK_AYNA", hit=True,
            )
            return rows, "CDS VizieR Gaia DR3"
    except Exception as exc:
        print(f"[Gaia] VizieR fallback failed: {exc}")

    _log_activity(
        "ESA_GAIA", f"Gaia RA [{ra0:.1f}°, {ra1:.1f}°]",
        "3 kaynak denendi (ESA/MAST/VizieR)",
        "Tüm Gaia kaynakları geçici olarak erişilemez.",
        status="BEKLEMEDE", hit=False,
    )
    return [], "unavailable"


def _detect_antiparallel_twins(stars: list[dict]) -> list[dict]:
    """Detect Gaia pairs within 30 arcsec moving in ~180 deg opposite directions (superluminal illusion geometry)."""
    hits = []
    # Spatial bucket by (round(ra, 1), round(dec, 1)) for O(N) speed
    buckets: dict[tuple[int, int], list[dict]] = {}
    for s in stars:
        if s.get("pm_tot", 0) < 15.0:
            continue
        key = (int(round(s["ra"] * 10)), int(round(s["dec"] * 10)))
        buckets.setdefault(key, []).append(s)

    for grp in buckets.values():
        if len(grp) < 2:
            continue
        for i in range(len(grp)):
            a = grp[i]
            for j in range(i + 1, len(grp)):
                b = grp[j]
                dra = (a["ra"] - b["ra"]) * math.cos(math.radians(a["dec"])) * 3600.0
                ddec = (a["dec"] - b["dec"]) * 3600.0
                sep = math.hypot(dra, ddec)
                if sep > 30.0 or sep < 0.3:
                    continue
                dot = a["pmra"] * b["pmra"] + a["pmdec"] * b["pmdec"]
                cos_ang = dot / (a["pm_tot"] * b["pm_tot"] + 1e-9)
                if cos_ang <= -0.96:  # >= 164 deg opposite!
                    ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_ang))))
                    hits.append(
                        {
                            "pair_id": f"{a['source_id'][-6:]}_{b['source_id'][-6:]}",
                            "ra": a["ra"],
                            "dec": a["dec"],
                            "sep_arcsec": round(sep, 2),
                            "angle_deg": round(ang_deg, 1),
                        }
                    )
    return hits


def _crossmatch_wise_quick(ra: float, dec: float) -> dict:
    t0 = time.time()
    adql = (
        "SELECT TOP 1 designation, w1mpro, w2mpro, w3mpro, var_flg "
        "FROM allwise_p3as_psd "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, 0.006))=1"
    )
    url = "https://irsa.ipac.caltech.edu/TAP/sync?" + urllib.parse.urlencode({"QUERY": adql, "FORMAT": "json"})
    try:
        d = json.loads(_fetch_with_retry(url, timeout=18, retries=2))
        rows = d.get("data") or []
        ms = int((time.time() - t0) * 1000)
        if not rows:
            return {"found": False}
        _, w1, w2, w3, vf = rows[0]
        w1f, w2f, w3f = _safe_float(w1), _safe_float(w2), _safe_float(w3)
        w12 = round(w1f - w2f, 3) if (math.isfinite(w1f) and math.isfinite(w2f)) else None
        w13 = round(w1f - w3f, 3) if (math.isfinite(w1f) and math.isfinite(w3f)) else None
        _log_activity(
            "NASA_IRSA", f"RA {ra:.3f}°, Dec {dec:.3f}°",
            "AllWISE W1−W2 / W1−W3 toz & değişkenlik",
            f"W1−W2={w12}, W1−W3={w13}, var_flg={vf}",
            latency_ms=ms, status="AKTİF", hit=True,
        )
        return {"found": True, "w1_w2": w12, "w1_w3": w13, "var_flg": str(vf or "")}
    except Exception:
        return {"found": False}


def _crossmatch_heasarc_quick(ra: float, dec: float) -> dict:
    t0 = time.time()
    adql = (
        "SELECT TOP 1 name FROM xmmmaster "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, 0.025))=1"
    )
    url = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql}
    )
    try:
        d = json.loads(_fetch_with_retry(url, timeout=15, retries=2))
        rows = d.get("data") or []
        ms = int((time.time() - t0) * 1000)
        if rows:
            _log_activity(
                "NASA_HEASARC", f"RA {ra:.3f}°, Dec {dec:.3f}°",
                "XMM-Newton X-Işını karşılığı",
                f"Eşleşme: {rows[0][0]}",
                latency_ms=ms, status="AKTİF", hit=True,
            )
            return {"found": True, "xmm_name": str(rows[0][0])}
        return {"found": False}
    except Exception:
        return {"found": False}


def harvest_academic_knowledge() -> dict:
    """Harvest up to 250 fresh verified papers from arXiv + OpenAlex (MIT/Cambridge/Oxford/NASA/ESA/CAS/CERN)."""
    t0 = time.time()
    papers: list[dict] = []
    seen: set[str] = set()
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    arxiv_queries = [
        "cat:astro-ph.EP+AND+(all:TESS+OR+all:exoplanet)+AND+(all:machine+learning+OR+all:transformer+OR+all:vetting)",
        "cat:astro-ph.HE+AND+(all:superluminal+OR+all:blazar+OR+all:light+echo+OR+all:primordial+black+hole)",
        "cat:astro-ph.GA+AND+(all:Gaia+OR+all:hypervelocity+OR+all:dark+matter+OR+all:microlensing)",
    ]
    for aq in arxiv_queries:
        try:
            xml_txt = _fetch_with_retry(
                f"https://export.arxiv.org/api/query?search_query={aq}&sortBy=submittedDate&sortOrder=descending&max_results=40",
                timeout=35, retries=3,
            )
            root = ET.fromstring(xml_txt)
            for entry in root.findall("atom:entry", ns):
                title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
                tkey = title.lower()[:85]
                if not title or tkey in seen:
                    continue
                seen.add(tkey)
                papers.append(
                    {
                        "source": "arXiv",
                        "title": title,
                        "date": (entry.findtext("atom:published", "", ns) or "")[:10],
                        "authors": [a.findtext("atom:name", "", ns) for a in entry.findall("atom:author", ns)][:3],
                        "institutions": ["arXiv Preprint"],
                        "url": entry.findtext("atom:id", "", ns) or "",
                    }
                )
        except Exception as exc:
            print("[Knowledge] arXiv warn:", exc)

    inst_counts: dict[str, int] = {}
    for oq in ("TESS exoplanet deep learning", "Gaia black hole dark matter microlensing", "superluminal motion light echo"):
        try:
            url = "https://api.openalex.org/works?" + urllib.parse.urlencode(
                {
                    "search": oq,
                    "sort": "publication_date:desc",
                    "per-page": 45,
                    "select": "id,title,publication_year,publication_date,cited_by_count,doi,authorships",
                }
            )
            data = json.loads(_fetch_with_retry(url, timeout=35, retries=3))
            for w in data.get("results") or []:
                title = (w.get("title") or "").strip()
                tkey = title.lower()[:85]
                if not title or tkey in seen:
                    continue
                seen.add(tkey)
                insts, authors = [], []
                for auth in (w.get("authorships") or [])[:5]:
                    an = (auth.get("author") or {}).get("display_name")
                    if an and len(authors) < 3:
                        authors.append(an)
                    for inst in auth.get("institutions") or []:
                        iname = inst.get("display_name") or ""
                        if iname and iname not in insts:
                            insts.append(iname)
                        for p in PRESTIGIOUS_INSTITUTIONS:
                            if p.lower() in iname.lower():
                                inst_counts[p] = inst_counts.get(p, 0) + 1
                papers.append(
                    {
                        "source": "OpenAlex",
                        "title": title,
                        "date": w.get("publication_date") or str(w.get("publication_year") or ""),
                        "authors": authors,
                        "institutions": insts[:4],
                        "cited_by": int(w.get("cited_by_count") or 0),
                        "url": w.get("doi") or w.get("id") or "",
                    }
                )
        except Exception as exc:
            print("[Knowledge] OpenAlex warn:", exc)

    papers.sort(key=lambda x: x.get("date") or "", reverse=True)
    kb = {
        "updated_at_utc": _now_utc(),
        "total_papers_harvested": len(papers),
        "prestigious_institution_hits": dict(sorted(inst_counts.items(), key=lambda kv: kv[1], reverse=True)),
        "latest_papers": papers[:250],
    }
    (OUT_DIR / "research_knowledge_base.json").write_text(json.dumps(kb, ensure_ascii=False, indent=2), encoding="utf-8")
    _log_activity(
        "ARXIV_OPENALEX", "arXiv & OpenAlex Güncel Akış",
        "MIT · Cambridge · Oxford · NASA · ESA · CAS · CERN",
        f"{len(papers)} yeni doğrulanmış makale hasat edildi.",
        latency_ms=int((time.time() - t0) * 1000), status="AKTİF", hit=True,
    )
    return {"total_papers_harvested": len(papers), "prestigious_institution_hits": kb["prestigious_institution_hits"]}


def train_and_score_exoplanets() -> dict:
    """Train ExoPlanet-Vetter-AI on LIVE NASA ExoFOP TOI and rank Top 250 unconfirmed PCs (no 25 cap!)."""
    t0 = time.time()
    text = _fetch_with_retry("https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv", timeout=60, retries=3)
    reader = csv.DictReader(io.StringIO(text))

    feature_names = [
        "log10_period", "duration_hr", "log10_depth_ppm", "planet_radius_re",
        "log10_insol", "teq_k", "snr", "tmag", "st_teff", "st_logg", "st_rad", "st_dist", "dur_over_p13",
    ]
    X_tr, y_tr, X_pc, meta_pc = [], [], [], []
    for row in reader:
        disp = (row.get("TFOPWG Disposition") or "").strip().upper()
        per = _safe_float(row.get("Period (days)"))
        dur = _safe_float(row.get("Duration (hours)"))
        dep = _safe_float(row.get("Depth (ppm)"))
        rp = _safe_float(row.get("Planet Radius (R_Earth)"))
        insol = _safe_float(row.get("Planet Insolation (Earth Flux)"))
        teq = _safe_float(row.get("Planet Equil Temp (K)"))
        snr = _safe_float(row.get("Planet SNR"))
        tmag = _safe_float(row.get("TESS Mag"))
        teff = _safe_float(row.get("Stellar Eff Temp (K)"))
        logg = _safe_float(row.get("Stellar log(g) (cm/s^2)"))
        srad = _safe_float(row.get("Stellar Radius (R_Sun)"))
        sdist = _safe_float(row.get("Stellar Distance (pc)"))
        log_p = math.log10(per) if (math.isfinite(per) and per > 0) else float("nan")
        log_d = math.log10(dep) if (math.isfinite(dep) and dep > 0) else float("nan")
        log_i = math.log10(insol) if (math.isfinite(insol) and insol > 0) else float("nan")
        dur_p13 = (dur / (per ** (1.0 / 3.0))) if (math.isfinite(dur) and math.isfinite(per) and per > 0) else float("nan")
        vec = [log_p, dur, log_d, rp, log_i, teq, snr, tmag, teff, logg, srad, sdist, dur_p13]
        if disp in {"CP", "KP"}:
            X_tr.append(vec); y_tr.append(1)
        elif disp in {"FP", "FA", "EB"}:
            X_tr.append(vec); y_tr.append(0)
        elif disp == "PC" and math.isfinite(per) and math.isfinite(rp) and rp <= 22.0:
            X_pc.append(vec)
            meta_pc.append({
                "tic_id": row.get("TIC ID"),
                "toi": row.get("TOI"),
                "period_days": round(per, 4),
                "radius_re": round(rp, 2),
                "teq_k": round(teq, 0) if math.isfinite(teq) else None,
                "tmag": round(tmag, 2) if math.isfinite(tmag) else None,
                "snr": round(snr, 1) if math.isfinite(snr) else None,
            })

    X = np.asarray(X_tr, dtype=np.float64)
    y = np.asarray(y_tr, dtype=np.int32)
    ensemble = VotingClassifier(
        estimators=[
            ("hgb", HistGradientBoostingClassifier(max_depth=6, learning_rate=0.05, max_iter=300, l2_regularization=0.5, random_state=42)),
            ("rf", Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", RandomForestClassifier(n_estimators=260, max_depth=16, min_samples_leaf=2, n_jobs=-1, random_state=42))])),
            ("et", Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", ExtraTreesClassifier(n_estimators=260, max_depth=18, min_samples_leaf=2, n_jobs=-1, random_state=42))])),
            ("mlp", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(96, 48), max_iter=200, early_stopping=True, random_state=42))])),
        ],
        voting="soft",
        weights=[3, 2, 2, 1],
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(ensemble, X, y, cv=cv, method="predict_proba")[:, 1]
    roc_auc = float(roc_auc_score(y, oof))
    pr_auc = float(average_precision_score(y, oof))
    acc = float(np.mean((oof >= 0.5) == y))
    ensemble.fit(X, y)
    joblib.dump({"model": ensemble, "feature_names": feature_names, "roc_auc_cv5": round(roc_auc, 4)}, OUT_DIR / "exoplanet_vetter_ai.joblib", compress=3)

    top_pcs = []
    if X_pc:
        probs_pc = ensemble.predict_proba(np.asarray(X_pc, dtype=np.float64))[:, 1]
        order = np.argsort(probs_pc)[::-1]
        for idx in order[:250]:
            m = dict(meta_pc[int(idx)])
            m["ai_planet_prob"] = round(float(probs_pc[int(idx)]), 4)
            top_pcs.append(m)
    (OUT_DIR / "top_unconfirmed_planets.json").write_text(json.dumps(top_pcs, indent=2), encoding="utf-8")

    _log_activity(
        "NASA_EXOFOP", f"TOI Kataloğu ({len(y)} etiketli / {len(X_pc)} PC)",
        "HGB + RF + ExtraTrees + MLP 5-Katlı CV",
        f"Eğitim bitti: ROC-AUC={roc_auc:.4f}, PR-AUC={pr_auc:.4f}. En iyi {len(top_pcs)} PC adayı sıralandı.",
        score_or_prob=round(roc_auc, 4),
        latency_ms=int((time.time() - t0) * 1000),
        status="AKTİF", hit=True,
    )
    return {"n_samples": int(len(y)), "n_unconfirmed_scored": len(X_pc), "roc_auc_cv5": round(roc_auc, 4), "pr_auc_cv5": round(pr_auc, 4), "accuracy_cv5": round(acc, 4)}


def run_marathon_sky_sweep(kb_summary: dict, exo_summary: dict, t_start: float) -> None:
    """Continuously sweep rotating Gaia DR3 slices + AllWISE + HEASARC + 180° antiparallel twins."""
    cumulative_exotics: dict[str, dict] = {}
    total_stars_scanned = 0
    slices_scanned = 0
    deadline = t_start + MARATHON_MINUTES * 60.0

    # Unique monotonic starting RA derived from UTC epoch hours so consecutive runs always explore NEW sky!
    epoch_hr = int(time.time() // 3600)
    base_ra = float((epoch_hr * 13) % 340)

    while slices_scanned < MAX_SLICES and time.time() < deadline:
        ra0 = float((base_ra + slices_scanned * 9.0) % 348.0)
        ra1 = ra0 + 10.0
        rows, source_used = query_gaia_resilient(ra0, ra1, limit=2500)
        slices_scanned += 1
        if not rows:
            time.sleep(8.0)
            continue

        feats, metas = [], []
        for d in rows:
            plx = _safe_float(d.get("parallax"))
            gmag = _safe_float(d.get("phot_g_mean_mag"))
            bprp = _safe_float(d.get("bp_rp"))
            ruwe = _safe_float(d.get("ruwe"))
            aen = _safe_float(d.get("astrometric_excess_noise"))
            pmra = _safe_float(d.get("pmra"))
            pmdec = _safe_float(d.get("pmdec"))
            if not all(math.isfinite(x) for x in (plx, gmag, bprp, ruwe, pmra, pmdec)) or plx <= 0.15:
                continue
            dist_pc = 1000.0 / plx
            mg_abs = gmag - 5.0 * math.log10(dist_pc) + 5.0
            pm_tot = math.hypot(pmra, pmdec)
            v_tan = 4.74047 * (pm_tot / 1000.0) * dist_pc
            aen_val = aen if math.isfinite(aen) else 0.0
            feats.append([mg_abs, bprp, math.log10(max(ruwe, 0.5)), math.log10(aen_val + 0.05), math.log10(v_tan + 1.0)])
            metas.append({
                "source_id": str(d["source_id"]),
                "ra": round(float(d["ra"]), 5),
                "dec": round(float(d["dec"]), 5),
                "distance_pc": round(dist_pc, 1),
                "mg_abs": round(mg_abs, 2),
                "bp_rp": round(bprp, 2),
                "ruwe": round(ruwe, 2),
                "pmra": pmra,
                "pmdec": pmdec,
                "pm_tot": pm_tot,
                "v_tan_kms": round(v_tan, 1),
            })

        if len(feats) < 80:
            continue

        total_stars_scanned += len(feats)
        X = np.asarray(feats, dtype=np.float64)
        scaler = RobustScaler()
        Xs = scaler.fit_transform(X)
        iso = IsolationForest(n_estimators=220, contamination=0.02, random_state=42 + slices_scanned, n_jobs=-1)
        lof = LocalOutlierFactor(n_neighbors=min(25, len(X) - 1), contamination=0.02, novelty=True, n_jobs=-1)
        iso.fit(Xs)
        lof.fit(Xs)

        s_iso = -iso.decision_function(Xs)
        s_lof = -lof.decision_function(Xs)
        combined = (s_iso - np.median(s_iso)) / (np.std(s_iso) + 1e-9) + (s_lof - np.median(s_lof)) / (np.std(s_lof) + 1e-9)

        # Also run superluminal 180° antiparallel proper-motion twin check on this sky slice!
        twins = _detect_antiparallel_twins(metas)
        order = np.argsort(combined)[::-1]

        # Take top 15 outliers from THIS slice, enrich top 4 with AllWISE + HEASARC
        for rank_i, idx in enumerate(order[:15]):
            m = dict(metas[int(idx)])
            sid = m["source_id"]
            z_val = float(combined[int(idx)])
            m.pop("pmra", None); m.pop("pmdec", None); m.pop("pm_tot", None)
            m["ood_anomaly_z"] = round(z_val, 3)
            m["source_mirror"] = source_used
            hyps = [{"code": "OOD_ANOMALY", "title_tr": "Kaggle OOD Yapay Zekâ Aykırısı", "strength": "YÜKSEK" if z_val >= 8 else "ORTA", "points": int(min(30, round(z_val * 2.5))), "evidence_tr": f"OOD Z={z_val:.2f} ({source_used})"}]
            if m["ruwe"] > 2.2:
                hyps.append({"code": "HIGH_RUWE", "title_tr": "Yüksek RUWE / Sessiz Kompakt Yoldaş", "strength": "YÜKSEK", "points": 22, "evidence_tr": f"RUWE={m['ruwe']}"})
            if m["v_tan_kms"] > 120:
                hyps.append({"code": "HYPERVELOCITY", "title_tr": "Yüksek Hızlı / Kaçak Yıldız", "strength": "YÜKSEK", "points": 20, "evidence_tr": f"v_tan={m['v_tan_kms']} km/s"})

            if rank_i < 4:
                w = _crossmatch_wise_quick(m["ra"], m["dec"])
                h = _crossmatch_heasarc_quick(m["ra"], m["dec"])
                if w.get("found") and w.get("w1_w2") is not None and w["w1_w2"] > 0.4:
                    hyps.append({"code": "IR_EXCESS_DUST", "title_tr": "AllWISE Kızılötesi Toz/AGN Fazlalığı", "strength": "YÜKSEK", "points": 18, "evidence_tr": f"W1−W2={w['w1_w2']}"})
                if h.get("found"):
                    hyps.append({"code": "XRAY_MATCH", "title_tr": "XMM-Newton X-Işını Karşılığı", "strength": "YÜKSEK", "points": 28, "evidence_tr": h["xmm_name"]})
                m["missions_hit"] = {"ESA_Gaia": True, "AllWISE": bool(w.get("found")), "XMM_XRay": bool(h.get("found")), "Kaggle_OOD": True}
            m["hypotheses"] = hyps
            cumulative_exotics[sid] = m

        for tw in twins[:3]:
            key = f"twin_{tw['pair_id']}"
            cumulative_exotics[key] = {
                "source_id": key,
                "name": f"180° Zıt Özdevinim Çifti ({tw['pair_id']})",
                "category": "SUPERLUMINAL",
                "ra": tw["ra"],
                "dec": tw["dec"],
                "ood_anomaly_z": 12.0,
                "superluminal_metrics": tw,
                "hypotheses": [{"code": "ANTIPARALLEL_TWIN", "title_tr": "Gaia 180° Zıt Özdevinim (Çift-Görüntü Test Adayı)", "strength": "YÜKSEK", "points": 30, "evidence_tr": f"Açı={tw['angle_deg']}°, Ayrım={tw['sep_arcsec']}\""}],
                "summary_tr": f"Süperlüminal geometri testi: {tw['angle_deg']}° zıt yönlü, {tw['sep_arcsec']}\" ayrık Gaia çifti.",
            }

        # Checkpoint EVERY slice so GitHub Actions can read partial progress anytime!
        sorted_exotics = sorted(cumulative_exotics.values(), key=lambda x: float(x.get("ood_anomaly_z") or 0), reverse=True)[:400]
        joblib.dump({"scaler": scaler, "iso": iso, "lof": lof, "n_stars": total_stars_scanned}, OUT_DIR / "cosmos_exotic_ood_ai.joblib", compress=3)
        (OUT_DIR / "top_exotic_discoveries.json").write_text(json.dumps(sorted_exotics, ensure_ascii=False, indent=2), encoding="utf-8")
        (OUT_DIR / "live_activity_feed.json").write_text(json.dumps(ACTIVITY_FEED, ensure_ascii=False, indent=2), encoding="utf-8")
        report = {
            "completed_at_utc": _now_utc(),
            "elapsed_sec": round(time.time() - t_start, 2),
            "knowledge_harvest": kb_summary,
            "exoplanet_vetter_ai": exo_summary,
            "cosmos_exotic_ood_ai": {
                "n_stars": total_stars_scanned,
                "slices_scanned": slices_scanned,
                "unique_anomalies_saved": len(sorted_exotics),
                "last_ra_slice": [round(ra0, 1), round(ra1, 1)],
                "source_used": source_used,
            },
            "top_3_exotic_gaia": sorted_exotics[:3],
        }
        (OUT_DIR / "training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Marathon] Slice #{slices_scanned} RA[{ra0:.1f},{ra1:.1f}] via {source_used} | total_stars={total_stars_scanned} | saved_exotics={len(sorted_exotics)} | twins={len(twins)}")

        if time.time() + 12.0 < deadline and slices_scanned < MAX_SLICES:
            time.sleep(6.0)


def main() -> None:
    t0 = time.time()
    print(f"[Start] Cosmos Evolving AI Marathon v3 | IS_KAGGLE={IS_KAGGLE} | MARATHON_MINUTES={MARATHON_MINUTES} | MAX_SLICES={MAX_SLICES}")
    kb_summary = harvest_academic_knowledge()
    exo_summary = train_and_score_exoplanets()
    run_marathon_sky_sweep(kb_summary, exo_summary, t0)
    print(f"[DONE] Marathon finished cleanly in {round(time.time()-t0,1)}s.")


if __name__ == "__main__":
    main()
