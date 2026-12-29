"""Self-Updating Quota-Smart Astrophysics AI Trainer (Kaggle CPU / Optional GPU).

Runs periodically via GitHub Actions -> Kaggle API:
1. Harvests fresh academic papers from arXiv + OpenAlex (MIT, Cambridge, Oxford, Caltech, NASA, ESA, CAS/NAOC).
2. Retrains ExoPlanet-Vetter-AI on LIVE NASA ExoFOP-TESS TOI catalog (CP/KP vs FP/FA/EB),
   evaluates 5-fold CV ROC-AUC, and scores ALL unconfirmed PC candidates to rank Top 25 best planet candidates.
3. Queries a rotating fresh sky slice of 2,500 real ESA Gaia DR3 stars (based on day-of-year so every run
   explores a brand-new part of the Milky Way!) and trains Cosmos-Exotic-OOD-AI to surface Top 25 anomalies.
"""

from __future__ import annotations

import csv
import io
import json
import math
import time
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

OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
HEADERS = {"User-Agent": "Cosmos-Evolving-AI-Trainer/2.0"}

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


def _fetch_text(url: str, timeout: int = 45) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "ignore")


def _safe_float(v) -> float:
    if v is None or v == "":
        return float("nan")
    try:
        f = float(v)
        return f if math.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def harvest_academic_knowledge() -> dict:
    """Harvest fresh astrophysics & AI discovery papers from arXiv + OpenAlex (MIT/Cambridge/ESA/NASA/CAS)."""
    print("[Knowledge] Harvesting latest arXiv + OpenAlex papers...")
    papers: list[dict] = []
    seen_titles: set[str] = set()

    # 1. arXiv astro-ph recent AI/exoplanet/exotic papers
    arxiv_queries = [
        "cat:astro-ph.EP+AND+(all:TESS+OR+all:exoplanet)+AND+(all:machine+learning+OR+all:transformer+OR+all:vetting)",
        "cat:astro-ph.HE+AND+(all:superluminal+OR+all:primordial+black+hole+OR+all:Hawking+star+OR+all:microlensing)",
    ]
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for aq in arxiv_queries:
        try:
            xml_txt = _fetch_text(
                f"https://export.arxiv.org/api/query?search_query={aq}&sortBy=submittedDate&sortOrder=descending&max_results=30",
                timeout=35,
            )
            root = ET.fromstring(xml_txt)
            for entry in root.findall("atom:entry", ns):
                title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
                tkey = title.lower()[:80]
                if not title or tkey in seen_titles:
                    continue
                seen_titles.add(tkey)
                pub = (entry.findtext("atom:published", "", ns) or "")[:10]
                link = entry.findtext("atom:id", "", ns) or ""
                authors = [a.findtext("atom:name", "", ns) for a in entry.findall("atom:author", ns)][:3]
                papers.append({
                    "source": "arXiv",
                    "title": title,
                    "date": pub,
                    "authors": authors,
                    "institutions": ["arXiv Preprint"],
                    "url": link,
                })
        except Exception as exc:
            print("[Knowledge] arXiv warn:", exc)

    # 2. OpenAlex recent works with institutional metadata (MIT, Cambridge, Oxford, NASA, ESA, CAS)
    oa_queries = [
        "TESS exoplanet deep learning vetting",
        "Gaia astrometry black hole dark matter microlensing",
        "superluminal motion light echo astrophysics",
    ]
    inst_counts: dict[str, int] = {}
    for oq in oa_queries:
        try:
            url = "https://api.openalex.org/works?" + urllib.parse.urlencode({
                "search": oq,
                "sort": "publication_date:desc",
                "per-page": 35,
                "select": "id,title,publication_year,publication_date,cited_by_count,doi,authorships",
            })
            data = json.loads(_fetch_text(url, timeout=35))
            for w in data.get("results") or []:
                title = (w.get("title") or "").strip()
                tkey = title.lower()[:80]
                if not title or tkey in seen_titles:
                    continue
                seen_titles.add(tkey)
                insts = []
                authors = []
                for auth in (w.get("authorships") or [])[:5]:
                    aname = (auth.get("author") or {}).get("display_name")
                    if aname and len(authors) < 3:
                        authors.append(aname)
                    for inst in auth.get("institutions") or []:
                        iname = inst.get("display_name") or ""
                        if iname and iname not in insts:
                            insts.append(iname)
                        for p in PRESTIGIOUS_INSTITUTIONS:
                            if p.lower() in iname.lower():
                                inst_counts[p] = inst_counts.get(p, 0) + 1
                papers.append({
                    "source": "OpenAlex",
                    "title": title,
                    "date": w.get("publication_date") or str(w.get("publication_year") or ""),
                    "authors": authors,
                    "institutions": insts[:3],
                    "cited_by": int(w.get("cited_by_count") or 0),
                    "url": w.get("doi") or w.get("id") or "",
                })
        except Exception as exc:
            print("[Knowledge] OpenAlex warn:", exc)

    papers.sort(key=lambda x: x.get("date") or "", reverse=True)
    kb = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "total_papers_harvested": len(papers),
        "prestigious_institution_hits": dict(sorted(inst_counts.items(), key=lambda kv: kv[1], reverse=True)),
        "latest_papers": papers[:40],
    }
    (OUT_DIR / "research_knowledge_base.json").write_text(json.dumps(kb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Knowledge] Harvested {len(papers)} unique papers. Institution hits: {kb['prestigious_institution_hits']}")
    return {
        "total_papers_harvested": len(papers),
        "prestigious_institution_hits": kb["prestigious_institution_hits"],
    }


def train_and_score_exoplanets() -> tuple[dict, list[dict]]:
    """Train evolving ExoPlanet-Vetter-AI on LIVE NASA ExoFOP TOI and rank Top 25 unconfirmed PCs."""
    print("[Model A] Downloading LIVE NASA ExoFOP TOI catalog...")
    text = _fetch_text("https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv", timeout=60)
    reader = csv.DictReader(io.StringIO(text))

    feature_names = [
        "log10_period", "duration_hr", "log10_depth_ppm", "planet_radius_re",
        "log10_insol", "teq_k", "snr", "tmag", "st_teff", "st_logg", "st_rad", "st_dist", "dur_over_p13",
    ]
    X_tr, y_tr = [], []
    X_pc, meta_pc = [], []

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
            X_tr.append(vec)
            y_tr.append(1)
        elif disp in {"FP", "FA", "EB"}:
            X_tr.append(vec)
            y_tr.append(0)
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

    hgb = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.05, max_iter=300, l2_regularization=0.5, random_state=42)
    rf = Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", RandomForestClassifier(n_estimators=260, max_depth=16, min_samples_leaf=2, n_jobs=-1, random_state=42))])
    et = Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", ExtraTreesClassifier(n_estimators=260, max_depth=18, min_samples_leaf=2, n_jobs=-1, random_state=42))])
    mlp = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(96, 48), max_iter=220, early_stopping=True, random_state=42))])

    ensemble = VotingClassifier(
        estimators=[("hgb", hgb), ("rf", rf), ("et", et), ("mlp", mlp)],
        voting="soft",
        weights=[3, 2, 2, 1],
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(ensemble, X, y, cv=cv, method="predict_proba")[:, 1]
    roc_auc = float(roc_auc_score(y, oof))
    pr_auc = float(average_precision_score(y, oof))
    acc = float(np.mean((oof >= 0.5) == y))
    print(f"[Model A] 5-Fold CV -> ROC-AUC={roc_auc:.4f}, PR-AUC={pr_auc:.4f}, Acc={acc:.4f} (n={len(y)})")

    ensemble.fit(X, y)
    joblib.dump({"model": ensemble, "feature_names": feature_names, "roc_auc_cv5": round(roc_auc, 4)}, OUT_DIR / "exoplanet_vetter_ai.joblib", compress=3)

    # Score ALL unconfirmed PC candidates and rank Top 25!
    top_pcs = []
    if X_pc:
        probs_pc = ensemble.predict_proba(np.asarray(X_pc, dtype=np.float64))[:, 1]
        order = np.argsort(probs_pc)[::-1]
        for idx in order[:25]:
            m = dict(meta_pc[int(idx)])
            m["ai_planet_prob"] = round(float(probs_pc[int(idx)]), 4)
            top_pcs.append(m)
    (OUT_DIR / "top_unconfirmed_planets.json").write_text(json.dumps(top_pcs, indent=2), encoding="utf-8")

    return {
        "n_samples": int(len(y)),
        "n_unconfirmed_scored": len(X_pc),
        "roc_auc_cv5": round(roc_auc, 4),
        "pr_auc_cv5": round(pr_auc, 4),
        "accuracy_cv5": round(acc, 4),
    }, top_pcs


def train_rotating_gaia_ood() -> tuple[dict, list[dict]]:
    """Query a rotating fresh 2,500-star ESA Gaia DR3 sky slice (advances every day!) and surface Top 25 exotics."""
    day_of_year = datetime.now(timezone.utc).timetuple().tm_yday
    ra0 = float((day_of_year * 17) % 340)
    ra1 = ra0 + 12.0
    print(f"[Model B] Rotating ESA Gaia DR3 sky slice: RA [{ra0:.1f}, {ra1:.1f}] (day={day_of_year})...")

    adql = (
        "SELECT TOP 2500 source_id, ra, dec, parallax, pmra, pmdec, "
        "phot_g_mean_mag, bp_rp, ruwe, astrometric_excess_noise "
        "FROM gaiadr3.gaia_source "
        f"WHERE ra BETWEEN {ra0:.2f} AND {ra1:.2f} AND dec BETWEEN -55.0 AND 55.0 "
        "AND phot_g_mean_mag BETWEEN 8.0 AND 14.0 AND parallax > 0.3 "
        "AND bp_rp IS NOT NULL AND ruwe IS NOT NULL"
    )
    url = "https://gea.esac.esa.int/tap-server/tap/sync?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql}
    )
    payload = json.loads(_fetch_text(url, timeout=60))
    cols = [m["name"] for m in payload.get("metadata", [])]
    rows = payload.get("data", [])

    feats, metas = [], []
    for rv in rows:
        d = dict(zip(cols, rv))
        plx = _safe_float(d.get("parallax"))
        gmag = _safe_float(d.get("phot_g_mean_mag"))
        bprp = _safe_float(d.get("bp_rp"))
        ruwe = _safe_float(d.get("ruwe"))
        aen = _safe_float(d.get("astrometric_excess_noise"))
        pmra = _safe_float(d.get("pmra"))
        pmdec = _safe_float(d.get("pmdec"))
        if not all(math.isfinite(x) for x in (plx, gmag, bprp, ruwe, pmra, pmdec)) or plx <= 0.1:
            continue
        dist_pc = 1000.0 / plx
        mg_abs = gmag - 5.0 * math.log10(dist_pc) + 5.0
        v_tan = 4.74047 * (math.hypot(pmra, pmdec) / 1000.0) * dist_pc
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
            "v_tan_kms": round(v_tan, 1),
        })

    X = np.asarray(feats, dtype=np.float64)
    scaler = RobustScaler()
    Xs = scaler.fit_transform(X)
    iso = IsolationForest(n_estimators=260, contamination=0.02, random_state=42, n_jobs=-1)
    lof = LocalOutlierFactor(n_neighbors=25, contamination=0.02, novelty=True, n_jobs=-1)
    iso.fit(Xs)
    lof.fit(Xs)

    s_iso = -iso.decision_function(Xs)
    s_lof = -lof.decision_function(Xs)
    combined = (s_iso - np.median(s_iso)) / (np.std(s_iso) + 1e-9) + (s_lof - np.median(s_lof)) / (np.std(s_lof) + 1e-9)
    order = np.argsort(combined)[::-1]
    top_exotic = []
    for idx in order[:25]:
        m = dict(metas[int(idx)])
        m["ood_anomaly_z"] = round(float(combined[int(idx)]), 3)
        top_exotic.append(m)

    joblib.dump({"scaler": scaler, "iso": iso, "lof": lof, "n_stars": len(X)}, OUT_DIR / "cosmos_exotic_ood_ai.joblib", compress=3)
    (OUT_DIR / "top_exotic_discoveries.json").write_text(json.dumps(top_exotic, indent=2), encoding="utf-8")
    return {"n_stars": int(len(X)), "ra_slice": [ra0, ra1]}, top_exotic


def main():
    t0 = time.time()
    kb_summary = harvest_academic_knowledge()
    rep_a, top_pcs = train_and_score_exoplanets()
    rep_b, top_exotic = train_rotating_gaia_ood()
    report = {
        "completed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "elapsed_sec": round(time.time() - t0, 2),
        "knowledge_harvest": kb_summary,
        "exoplanet_vetter_ai": rep_a,
        "cosmos_exotic_ood_ai": rep_b,
        "top_3_unconfirmed_planets": top_pcs[:3],
        "top_3_exotic_gaia": top_exotic[:3],
    }
    (OUT_DIR / "training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[DONE] Self-Evolving AI v2 Report:", json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
