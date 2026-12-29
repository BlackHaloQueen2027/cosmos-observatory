"""Quota-Saving Two-Tier Cloud Bridge: Hugging Face / Local General Scan -> Kaggle API Deep Verification."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .memory import PROJECT_ROOT, REPORTS_DIR, list_targets, upsert_target

KAGGLE_JOBS_DIR = PROJECT_ROOT / "kaggle_jobs"
KAGGLE_JOBS_DIR.mkdir(parents=True, exist_ok=True)
KAGGLE_STATE_FILE = REPORTS_DIR / "kaggle_bridge_state.json"

DEFAULT_KAGGLE_USERNAME = os.environ.get("KAGGLE_USERNAME", "ecesuaslan")
DEFAULT_KERNEL_SLUG = "cosmos-deep-exotic-verifier"


def _find_kaggle_exe() -> str:
    # Prefer the sibling venv kaggle.exe where we installed kaggle==2.2.6
    cand = Path(sys.executable).parent / ("kaggle.exe" if os.name == "nt" else "kaggle")
    if cand.exists():
        return str(cand)
    return "kaggle"


def _run_kaggle(args: list[str], timeout: int = 60) -> tuple[int, str, str]:
    exe = _find_kaggle_exe()
    env = os.environ.copy()
    # Never print or log credentials; let kaggle CLI read ~/.kaggle/access_token or KAGGLE_API_TOKEN natively
    proc = subprocess.run(
        [exe, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()


def select_suspicious_queue(min_score: int = 20, max_targets: int = 12) -> list[dict[str, Any]]:
    """Select ONLY suspicious / rule-breaker / exotic targets from local/HF memory to save Kaggle quota."""
    all_t = list_targets()
    picked = [
        {
            "target_key": t["target_key"],
            "name": t["name"],
            "tic_id": t.get("tic_id"),
            "ra": t["ra"],
            "dec": t["dec"],
            "local_score": t["exotic_score"],
            "primary_class": t["primary_class"],
        }
        for t in all_t
        if int(t.get("exotic_score", 0)) >= min_score
    ]
    return picked[:max_targets]


_KAGGLE_WORKER_SCRIPT = '''"""Standalone Kaggle Deep Verifier — runs multi-sector deep analysis ONLY on queued suspicious targets."""
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
import urllib.parse
import urllib.request
import numpy as np

TARGETS = __TARGETS_JSON__

OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")


def http_json(url, data=None, timeout=25):
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "Cosmos-Kaggle-DeepVerifier/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "ignore"))


def deep_gaia(ra, dec):
    q = (
        "SELECT TOP 5 source_id,ra,dec,parallax,parallax_error,pmra,pmdec,phot_g_mean_mag,"
        "bp_rp,ruwe,astrometric_excess_noise,radial_velocity,phot_variable_flag,non_single_star "
        "FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra:.6f},{dec:.6f},0.01)) "
        "ORDER BY phot_g_mean_mag ASC"
    )
    url = "https://gea.esac.esa.int/tap-server/tap/sync?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q}
    )
    try:
        d = http_json(url, timeout=25)
        cols = [m["name"] for m in d.get("metadata", [])]
        rows = d.get("data", [])
        if not rows:
            return {"found": False}
        row = dict(zip(cols, rows[0]))
        return {"found": True, "n_cone_sources": len(rows), "primary": row}
    except Exception as exc:
        return {"found": False, "error": str(exc)[:120]}


def deep_mast_sector_inventory(tic_id):
    if not tic_id:
        return {"n_sectors": 0, "sectors": [], "missions": []}
    payload = {
        "service": "Mast.Caom.Filtered",
        "format": "json",
        "params": {
            "columns": "obs_collection,provenance_name,sequence_number,dataproduct_type,dataURL",
            "filters": [{"paramName": "target_name", "values": [str(int(tic_id))]}],
        },
    }
    try:
        data = urllib.parse.urlencode({"request": json.dumps(payload)}).encode()
        d = http_json("https://mast.stsci.edu/api/v0/invoke", data=data, timeout=25)
        rows = d.get("data") or []
        secs = sorted({int(r["sequence_number"]) for r in rows if r.get("obs_collection") == "TESS" and r.get("sequence_number") is not None})
        missions = sorted({str(r["obs_collection"]) for r in rows if r.get("obs_collection")})
        return {"n_sectors": len(secs), "sectors": secs, "missions": missions}
    except Exception as exc:
        return {"n_sectors": 0, "sectors": [], "missions": [], "error": str(exc)[:120]}


def deep_irsa_neowise(ra, dec):
    q = (
        "SELECT TOP 20 mjd,w1mpro,w2mpro,w1sigmpro,w2sigmpro FROM neowiser_p1bs_psd "
        f"WHERE CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra:.6f},{dec:.6f},0.004))=1"
    )
    url = "https://irsa.ipac.caltech.edu/TAP/sync?" + urllib.parse.urlencode({"QUERY": q, "FORMAT": "json"})
    try:
        d = http_json(url, timeout=25)
        rows = d.get("data", [])
        if not rows:
            return {"found": False, "n_epochs": 0}
        w1 = [float(r[1]) for r in rows if r[1] is not None]
        w2 = [float(r[2]) for r in rows if r[2] is not None]
        return {
            "found": True,
            "n_epochs": len(rows),
            "w1_std": round(float(np.std(w1)), 4) if len(w1) >= 3 else None,
            "w2_std": round(float(np.std(w2)), 4) if len(w2) >= 3 else None,
            "w1_w2_mean": round(float(np.mean(w1) - np.mean(w2)), 3) if (w1 and w2) else None,
        }
    except Exception as exc:
        return {"found": False, "error": str(exc)[:120]}


def main():
    t0 = time.time()
    results = []
    for item in TARGETS:
        print(f"[Kaggle Deep] Processing {item['name']} (RA={item['ra']}, Dec={item['dec']})...")
        g = deep_gaia(item["ra"], item["dec"])
        m = deep_mast_sector_inventory(item.get("tic_id"))
        nw = deep_irsa_neowise(item["ra"], item["dec"])
        results.append({
            "target_key": item["target_key"],
            "name": item["name"],
            "tic_id": item.get("tic_id"),
            "ra": item["ra"],
            "dec": item["dec"],
            "local_score": item.get("local_score", 0),
            "deep_gaia": g,
            "deep_mast_inventory": m,
            "deep_neowise_timeseries": nw,
            "verified_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        })
    summary = {
        "completed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "n_targets": len(results),
        "elapsed_sec": round(time.time() - t0, 2),
        "results": results,
    }
    out_file = OUT_DIR / "deep_results.json"
    out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Kaggle Deep] Saved {out_file} ({len(results)} targets in {summary['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
'''


def build_kaggle_deep_bundle(
    targets: list[dict[str, Any]],
    accelerator: str = "cpu",
    username: str = DEFAULT_KAGGLE_USERNAME,
    slug: str = DEFAULT_KERNEL_SLUG,
) -> tuple[Path, str]:
    """Generate a self-contained Kaggle deep-verification kernel bundle for ONLY suspicious targets."""
    job_dir = KAGGLE_JOBS_DIR / slug
    job_dir.mkdir(parents=True, exist_ok=True)
    acc = accelerator.lower().strip()
    enable_gpu = acc == "gpu"
    enable_tpu = acc == "tpu"

    script_text = _KAGGLE_WORKER_SCRIPT.replace(
        "__TARGETS_JSON__",
        json.dumps(targets, ensure_ascii=False, indent=2),
    )
    (job_dir / "deep_verify_worker.py").write_text(script_text, encoding="utf-8")

    kernel_ref = f"{username}/{slug}"
    meta = {
        "id": kernel_ref,
        "title": "Cosmos Deep Exotic Verifier",
        "code_file": "deep_verify_worker.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true" if enable_gpu else "false",
        "enable_tpu": "true" if enable_tpu else "false",
        "enable_internet": "true",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (job_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return job_dir, kernel_ref


def _save_bridge_state(state: dict[str, Any]) -> None:
    try:
        KAGGLE_STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def load_bridge_state() -> dict[str, Any]:
    if KAGGLE_STATE_FILE.exists():
        try:
            return json.loads(KAGGLE_STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "kernel_ref": f"{DEFAULT_KAGGLE_USERNAME}/{DEFAULT_KERNEL_SLUG}",
        "last_push_utc": None,
        "last_accelerator": "cpu",
        "last_n_targets": 0,
        "last_status": "Henüz Kaggle'a iş gönderilmedi.",
    }


def dispatch_suspicious_to_kaggle(
    accelerator: str = "cpu",
    min_score: int = 20,
    max_targets: int = 12,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Pack ONLY suspicious targets and push them to Kaggle API on chosen accelerator (cpu/gpu/tpu)."""
    queue = select_suspicious_queue(min_score=min_score, max_targets=max_targets)
    if not queue:
        return {"ok": False, "message": f"Eşik (puan ≥ {min_score}) üstünde şüpheli hedef yok; Kaggle kotası korundu."}

    job_dir, kernel_ref = build_kaggle_deep_bundle(queue, accelerator=accelerator)
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "kernel_ref": kernel_ref,
            "accelerator": accelerator,
            "n_targets": len(queue),
            "job_dir": str(job_dir),
        }

    rc, out, err = _run_kaggle(["kernels", "push", "-p", str(job_dir)], timeout=60)
    state = {
        "kernel_ref": kernel_ref,
        "last_push_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "last_accelerator": accelerator,
        "last_n_targets": len(queue),
        "last_status": out or err,
        "ok": rc == 0,
    }
    _save_bridge_state(state)
    return {
        "ok": rc == 0,
        "kernel_ref": kernel_ref,
        "accelerator": accelerator,
        "n_targets": len(queue),
        "stdout": out,
        "stderr": err,
    }


def check_kaggle_job_status(kernel_ref: str | None = None) -> dict[str, Any]:
    st = load_bridge_state()
    ref = kernel_ref or st.get("kernel_ref") or f"{DEFAULT_KAGGLE_USERNAME}/{DEFAULT_KERNEL_SLUG}"
    rc, out, err = _run_kaggle(["kernels", "status", ref], timeout=30)
    st["last_status"] = out or err
    _save_bridge_state(st)
    return {"ok": rc == 0, "kernel_ref": ref, "status_text": out or err}


def pull_kaggle_deep_results(kernel_ref: str | None = None) -> dict[str, Any]:
    st = load_bridge_state()
    ref = kernel_ref or st.get("kernel_ref") or f"{DEFAULT_KAGGLE_USERNAME}/{DEFAULT_KERNEL_SLUG}"
    out_dir = REPORTS_DIR / "kaggle_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    rc, out, err = _run_kaggle(["kernels", "output", ref, "-p", str(out_dir)], timeout=60)
    res_file = out_dir / "deep_results.json"
    if rc != 0 or not res_file.exists():
        return {"ok": False, "kernel_ref": ref, "stdout": out, "stderr": err, "message": "deep_results.json henüz hazır değil."}

    data = json.loads(res_file.read_text(encoding="utf-8"))
    return {
        "ok": True,
        "kernel_ref": ref,
        "n_results": len(data.get("results") or []),
        "completed_at_utc": data.get("completed_at_utc"),
        "results": data.get("results") or [],
    }
