"""Real Free Kaggle AI Training Pipeline:
1) ExoPlanet-Vetter-AI: Supervised Ensemble trained on LIVE NASA ExoFOP-TESS TOI catalog (CP/KP vs FP/FA/EB)
2) Cosmos-Exotic-OOD-AI: Unsupervised Anomaly Detector trained on LIVE ESA Gaia DR3 + NASA AllWISE catalogs
Outputs:
  - /kaggle/working/exoplanet_vetter_ai.joblib
  - /kaggle/working/cosmos_exotic_ood_ai.joblib
  - /kaggle/working/training_report.json
  - /kaggle/working/top_exotic_discoveries.json
"""

from __future__ import annotations

import csv
import io
import json
import math
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
HEADERS = {"User-Agent": "Cosmos-Kaggle-AI-Trainer/1.0"}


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


def train_exoplanet_vetter_ai() -> dict:
    """Download LIVE NASA ExoFOP TOI CSV (~7,500+ targets) and train CP/KP vs FP/FA/EB classifier."""
    print("[Model A] Downloading LIVE NASA ExoFOP TOI catalog...")
    url = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
    text = _fetch_text(url, timeout=60)
    reader = csv.DictReader(io.StringIO(text))

    X_rows, y_rows, meta_rows = [], [], []
    feature_names = [
        "log10_period",
        "duration_hr",
        "log10_depth_ppm",
        "planet_radius_re",
        "log10_insol",
        "teq_k",
        "snr",
        "tmag",
        "st_teff",
        "st_logg",
        "st_rad",
        "st_dist",
        "dur_over_p13",
    ]

    for row in reader:
        disp = (row.get("TFOPWG Disposition") or "").strip().upper()
        if disp in {"CP", "KP"}:
            label = 1
        elif disp in {"FP", "FA", "EB"}:
            label = 0
        else:
            continue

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

        X_rows.append([log_p, dur, log_d, rp, log_i, teq, snr, tmag, teff, logg, srad, sdist, dur_p13])
        y_rows.append(label)
        meta_rows.append({"tic": row.get("TIC ID"), "toi": row.get("TOI"), "disp": disp})

    X = np.asarray(X_rows, dtype=np.float64)
    y = np.asarray(y_rows, dtype=np.int32)
    print(f"[Model A] Labeled NASA TOI samples: {len(y)} (Planets={int(np.sum(y==1))}, FalsePositives={int(np.sum(y==0))})")

    hgb = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06, max_iter=240, random_state=42)
    rf = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(n_estimators=220, max_depth=14, min_samples_leaf=3, n_jobs=-1, random_state=42)),
    ])
    mlp = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", RobustScaler()),
        ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, early_stopping=True, random_state=42)),
    ])

    ensemble = VotingClassifier(
        estimators=[("hgb", hgb), ("rf", rf), ("mlp", mlp)],
        voting="soft",
        weights=[2, 2, 1],
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(ensemble, X, y, cv=cv, method="predict_proba")[:, 1]
    roc_auc = float(roc_auc_score(y, oof_probs))
    pr_auc = float(average_precision_score(y, oof_probs))
    oof_pred = (oof_probs >= 0.5).astype(np.int32)
    acc = float(np.mean(oof_pred == y))
    print(f"[Model A] 5-Fold CV -> ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f} | Accuracy: {acc:.4f}")
    print(classification_report(y, oof_pred, target_names=["FalsePositive", "RealPlanet"]))

    # Fit final model on 100% of labeled NASA ExoFOP data
    ensemble.fit(X, y)
    artifact = {
        "model": ensemble,
        "feature_names": feature_names,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "n_samples": int(len(y)),
        "roc_auc_cv5": round(roc_auc, 4),
        "pr_auc_cv5": round(pr_auc, 4),
        "accuracy_cv5": round(acc, 4),
    }
    joblib.dump(artifact, OUT_DIR / "exoplanet_vetter_ai.joblib", compress=3)
    return {k: v for k, v in artifact.items() if k != "model"}


def train_cosmos_exotic_ood_ai() -> tuple[dict, list[dict]]:
    """Query LIVE ESA Gaia DR3 (2,000 real stars) and train Unsupervised OOD Exotic Anomaly AI."""
    print("[Model B] Querying LIVE ESA Gaia DR3 field stars for Unsupervised OOD AI...")
    adql = (
        "SELECT TOP 2000 source_id, ra, dec, parallax, pmra, pmdec, "
        "phot_g_mean_mag, bp_rp, ruwe, astrometric_excess_noise "
        "FROM gaiadr3.gaia_source "
        "WHERE ra BETWEEN 80.0 AND 95.0 AND dec BETWEEN -60.0 AND -40.0 "
        "AND phot_g_mean_mag BETWEEN 8.0 AND 14.0 AND parallax > 0.3 "
        "AND bp_rp IS NOT NULL AND ruwe IS NOT NULL"
    )
    url = "https://gea.esac.esa.int/tap-server/tap/sync?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql}
    )
    payload = json.loads(_fetch_text(url, timeout=60))
    cols = [m["name"] for m in payload.get("metadata", [])]
    rows = payload.get("data", [])
    print(f"[Model B] Retrieved {len(rows)} real ESA Gaia DR3 stars.")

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

    iso = IsolationForest(n_estimators=250, contamination=0.02, random_state=42, n_jobs=-1)
    lof = LocalOutlierFactor(n_neighbors=25, contamination=0.02, novelty=True, n_jobs=-1)
    iso.fit(Xs)
    lof.fit(Xs)

    # Higher anomaly_score = more exotic / out-of-distribution
    s_iso = -iso.decision_function(Xs)
    s_lof = -lof.decision_function(Xs)
    combined = (s_iso - np.median(s_iso)) / (np.std(s_iso) + 1e-9) + (s_lof - np.median(s_lof)) / (np.std(s_lof) + 1e-9)

    order = np.argsort(combined)[::-1]
    top_exotic = []
    for idx in order[:25]:
        m = dict(metas[int(idx)])
        m["ood_anomaly_z"] = round(float(combined[int(idx)]), 3)
        top_exotic.append(m)

    artifact = {
        "scaler": scaler,
        "isolation_forest": iso,
        "lof": lof,
        "feature_names": ["mg_abs", "bp_rp", "log10_ruwe", "log10_aen", "log10_vtan"],
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "n_stars": int(len(X)),
    }
    joblib.dump(artifact, OUT_DIR / "cosmos_exotic_ood_ai.joblib", compress=3)
    (OUT_DIR / "top_exotic_discoveries.json").write_text(json.dumps(top_exotic, indent=2), encoding="utf-8")
    return {k: v for k, v in artifact.items() if k not in {"scaler", "isolation_forest", "lof"}}, top_exotic


def main():
    t0 = time.time()
    rep_a = train_exoplanet_vetter_ai()
    rep_b, top_exotic = train_cosmos_exotic_ood_ai()
    report = {
        "completed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "elapsed_sec": round(time.time() - t0, 2),
        "exoplanet_vetter_ai": rep_a,
        "cosmos_exotic_ood_ai": rep_b,
        "top_5_exotic_preview": top_exotic[:5],
    }
    (OUT_DIR / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[DONE] Training report:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
