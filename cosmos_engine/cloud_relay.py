"""Bulletproof Kaggle <-> GitHub 7/24 Relay CLI (Zero inline YAML Python!).

Called every 3 hours by GitHub Actions (`.github/workflows/cosmos_24_7.yml`) or manually:
1. Seeds cumulative registry from local sibling observatories when present (local PC only).
2. Checks `ecesuaslan/cosmos-evolving-ai-v2` & `ecesuaslan/cosmos-deep-exotic-verifier` status on Kaggle.
3. Pulls latest Kaggle outputs whenever available and merges them cumulatively (NO 25-item overwrite!).
4. Runs 1 fast live multi-satellite discovery batch (Gaia + AllWISE + HEASARC + 4-band CV) so every cycle
   adds brand-new inspected targets and real-time telemetry even while Kaggle is mid-marathon.
5. Re-dispatches Kaggle marathon ONLY when it is NOT already RUNNING/QUEUED (CPU=0 GPU quota by default).
6. Rebuilds static GitHub Pages `docs/catalog.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .build_pages import build_static_catalog
from .live_discovery import discover_live_exotic_batch
from .memory import PROJECT_ROOT, REPORTS_DIR
from .pipeline import analyze_cosmic_target
from .registry import (
    TRAINED_DIR,
    load_registry,
    merge_kaggle_outputs_into_registry,
    record_site_activity,
    save_registry,
    seed_from_local_observatories,
)

MARATHON_KERNEL_REF = "ecesuaslan/cosmos-evolving-ai-v2"
MARATHON_DIR = PROJECT_ROOT / "kaggle_trainer"
DEEP_KERNEL_REF = "ecesuaslan/cosmos-deep-exotic-verifier"


def _find_kaggle_exe() -> str:
    cand = Path(sys.executable).parent / ("kaggle.exe" if os.name == "nt" else "kaggle")
    return str(cand) if cand.exists() else "kaggle"


def _kaggle_cmd(args: list[str], timeout: int = 90) -> tuple[int, str, str]:
    exe = _find_kaggle_exe()
    try:
        proc = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout)
        return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()
    except Exception as exc:
        return 1, "", str(exc)


def _has_kaggle_auth() -> bool:
    if os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY"):
        return True
    home = Path.home() / ".kaggle"
    return (home / "access_token").exists() or (home / "kaggle.json").exists()


def _parse_status_state(status_text: str) -> str:
    up = (status_text or "").upper()
    if "RUNNING" in up:
        return "RUNNING"
    if "QUEUED" in up:
        return "QUEUED"
    if "COMPLETE" in up:
        return "COMPLETE"
    if "ERROR" in up:
        return "ERROR"
    if "CANCEL" in up:
        return "CANCELLED"
    return "UNKNOWN"


def _update_kernel_accelerator(enable_gpu: bool) -> None:
    meta_path = MARATHON_DIR / "kernel-metadata.json"
    if not meta_path.exists():
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["enable_gpu"] = "true" if enable_gpu else "false"
    meta["enable_tpu"] = "false"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def run_relay(
    accelerator: str = "cpu",
    live_batch_limit: int = 6,
    skip_kaggle: bool = False,
    skip_live_scan: bool = False,
    actor: str = "GitHub Relay AI",
) -> dict[str, Any]:
    reg = load_registry()

    # 1. Seed from local SQLite observatories if running on the user's PC
    seed_counts = seed_from_local_observatories(reg)
    summary: dict[str, Any] = {
        "started_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "seed_counts": seed_counts,
        "kaggle_status_before": "SKIPPED",
        "kaggle_merged_items": 0,
        "kaggle_dispatched": False,
        "live_targets_scanned": 0,
    }

    # 2. Kaggle Status -> Pull -> Merge -> Smart Re-Dispatch
    if not skip_kaggle and _has_kaggle_auth():
        rc, out, err = _kaggle_cmd(["kernels", "status", MARATHON_KERNEL_REF], timeout=35)
        st_text = out or err
        state = _parse_status_state(st_text)
        summary["kaggle_status_before"] = state
        reg["meta"]["active_kaggle_kernel"] = MARATHON_KERNEL_REF
        reg["meta"]["active_kaggle_status"] = state

        # Pull outputs when COMPLETE or ERROR (checkpointed slices still exist!)
        if state in {"COMPLETE", "ERROR", "CANCELLED"}:
            TRAINED_DIR.mkdir(parents=True, exist_ok=True)
            _kaggle_cmd(["kernels", "output", MARATHON_KERNEL_REF, "-p", str(TRAINED_DIR)], timeout=90)
            merged = merge_kaggle_outputs_into_registry(TRAINED_DIR, reg, persist=False)
            summary["kaggle_merged_items"] = merged
            record_site_activity(
                "KAGGLE_CLOUD",
                MARATHON_KERNEL_REF,
                "Çıktı çekme & kümülatif birleştirme",
                f"Durum={state} → {merged} yeni kayıt kataloğa eklendi (eski veriler korundu).",
                actor=actor, status="AKTİF", hit=True, persist=False, reg=reg,
            )

        # Also attempt pulling deep verifier outputs if present
        deep_out = REPORTS_DIR / "kaggle_outputs"
        deep_out.mkdir(parents=True, exist_ok=True)
        _kaggle_cmd(["kernels", "output", DEEP_KERNEL_REF, "-p", str(deep_out)], timeout=45)

        # Re-dispatch marathon kernel ONLY if not already running/queued
        if state not in {"RUNNING", "QUEUED"}:
            use_gpu = accelerator.lower() == "gpu"
            _update_kernel_accelerator(enable_gpu=use_gpu)
            prc, pout, perr = _kaggle_cmd(["kernels", "push", "-p", str(MARATHON_DIR)], timeout=60)
            dispatched = prc == 0
            summary["kaggle_dispatched"] = dispatched
            reg["meta"]["active_kaggle_status"] = "QUEUED" if dispatched else f"PUSH_ERR"
            record_site_activity(
                "KAGGLE_CLOUD",
                MARATHON_KERNEL_REF,
                f"Otomatik yeniden başlatma ({'GPU' if use_gpu else 'CPU — 0 GPU kotası'})",
                pout if dispatched else (perr or "push başarısız")[:140],
                actor=actor, status="AKTİF" if dispatched else "BEKLEMEDE", hit=dispatched, persist=False, reg=reg,
            )
        else:
            record_site_activity(
                "KAGGLE_CLOUD",
                MARATHON_KERNEL_REF,
                "Aktif maraton kontrolü",
                f"Kaggle zaten {state} durumunda — kesintisiz devam etmesi için dokunulmadı.",
                actor=actor, status="AKTİF", hit=True, persist=False, reg=reg,
            )
    else:
        record_site_activity(
            "KAGGLE_CLOUD",
            MARATHON_KERNEL_REF,
            "Kaggle bağlantı kontrolü",
            "Kaggle token bulunamadı veya atlandı.",
            actor=actor, status="BEKLEMEDE", hit=False, persist=False, reg=reg,
        )

    save_registry(reg)

    # 3. Fast live multi-satellite discovery batch directly inside Relay
    if not skip_live_scan and live_batch_limit > 0:
        batch = discover_live_exotic_batch(limit=live_batch_limit)
        scanned = 0
        for item in batch:
            try:
                analyze_cosmic_target(
                    name=item["name"],
                    ra=item["ra"],
                    dec=item["dec"],
                    tic_id=item.get("tic_id"),
                    target_key=item["target_key"],
                    actor=actor,
                )
                scanned += 1
            except Exception as exc:
                print(f"[Relay] Skip {item.get('name')}: {exc}")
        summary["live_targets_scanned"] = scanned

    # 4. Rebuild static GitHub Pages catalog (`docs/catalog.json`)
    out_path = build_static_catalog()
    summary["catalog_path"] = str(out_path)
    summary["catalog_size_kb"] = round(out_path.stat().st_size / 1024.0, 1)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cosmos 7/24 Kaggle <-> GitHub Cloud Relay")
    parser.add_argument("--accelerator", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--live-batch", type=int, default=6)
    parser.add_argument("--skip-kaggle", action="store_true")
    parser.add_argument("--skip-live-scan", action="store_true")
    parser.add_argument("--actor", type=str, default="GitHub Relay AI")
    args = parser.parse_args(argv)
    res = run_relay(
        accelerator=args.accelerator,
        live_batch_limit=args.live_batch,
        skip_kaggle=args.skip_kaggle,
        skip_live_scan=args.skip_live_scan,
        actor=args.actor,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
