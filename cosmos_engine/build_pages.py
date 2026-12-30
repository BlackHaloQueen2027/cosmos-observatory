"""Build static GitHub Pages catalog (docs/catalog.json) from cumulative_registry.json."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .memory import PROJECT_ROOT
from .registry import load_registry, seed_from_local_observatories

DOCS_DIR = PROJECT_ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def build_static_catalog(seed_local: bool = False) -> Path:
    reg = load_registry()
    if seed_local:
        seed_from_local_observatories(reg)

    celestial = reg.get("celestial_objects") or []
    exoplanets = reg.get("exoplanet_candidates") or []
    papers = reg.get("literature_papers") or []

    # Compute institution counts dynamically across ALL cumulative papers
    inst_counts: dict[str, int] = {}
    for p in papers:
        for tag in p.get("institution_tags") or []:
            inst_counts[tag] = inst_counts.get(tag, 0) + 1
    inst_sorted = dict(sorted(inst_counts.items(), key=lambda kv: kv[1], reverse=True))

    superluminal_count = sum(1 for x in celestial if x.get("category") == "SUPERLUMINAL" or x.get("superluminal_metrics"))
    high_exotic_count = sum(1 for x in celestial if x.get("primary_class") == "EXOTIC_HIGH_PRIORITY")

    payload: dict[str, Any] = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "meta": reg.get("meta") or {},
        "counts": {
            "celestial_total": len(celestial),
            "high_exotic": high_exotic_count,
            "superluminal_total": superluminal_count,
            "exoplanets_total": len(exoplanets),
            "papers_total": len(papers),
            "total_inspections": int((reg.get("meta") or {}).get("total_inspections") or 0),
        },
        "site_telemetry": reg.get("site_telemetry") or {},
        "activity_stream": (reg.get("activity_stream") or [])[:180],
        "agent_live_snapshot": (reg.get("activity_stream") or [])[:25],
        "ai_evolution": reg.get("ai_evolution") or {"latest_report": {}, "history": []},
        "institution_counts": inst_sorted,
        "celestial_objects": celestial,
        "exoplanet_candidates": exoplanets,
        "literature_papers": papers,
    }

    out = DOCS_DIR / "catalog.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return out


if __name__ == "__main__":
    p = build_static_catalog(seed_local=False)
    print(f"Built unified GitHub Pages catalog: {p} ({p.stat().st_size / 1024:.1f} KB)")
