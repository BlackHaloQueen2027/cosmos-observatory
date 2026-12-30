"""Build all 4 static GitHub Pages JSON data packs for the 3 independent online observatories:

- docs/live_state.json       (fast real-time telemetry, online_agents & cross-site handoffs)
- docs/catalog.json          (Site 2: Unified Multi-Satellite & 3-Site Workflow Hub)
- docs/exoplanet_data.json   (Site 1: TESS Exoplanet & 10-Test Falsification Observatory)
- docs/superluminal_data.json (Site 3: Superluminal, Light-Echo, Twin Lab & 1,000+ Papers)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .memory import PROJECT_ROOT
from .registry import load_registry, seed_from_local_observatories

DOCS_DIR = PROJECT_ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def _compute_inst_counts(papers: list[dict[str, Any]]) -> dict[str, int]:
    inst_counts: dict[str, int] = {}
    for p in papers:
        for tag in p.get("institution_tags") or []:
            inst_counts[tag] = inst_counts.get(tag, 0) + 1
    return dict(sorted(inst_counts.items(), key=lambda kv: kv[1], reverse=True))


def build_all_online_sites(seed_local: bool = False) -> dict[str, Path]:
    reg = load_registry()
    if seed_local:
        seed_from_local_observatories(reg)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    celestial = reg.get("celestial_objects") or []
    exoplanets = reg.get("exoplanet_candidates") or []
    papers = reg.get("literature_papers") or []
    exo_dossiers = reg.get("exoplanet_dossiers") or {}
    sl_dossiers = reg.get("superluminal_dossiers") or {}
    wf = reg.get("cross_site_workflow") or {}
    online_agents = reg.get("online_agents") or {}
    inst_sorted = _compute_inst_counts(papers)

    superluminal_count = sum(1 for x in celestial if x.get("category") == "SUPERLUMINAL" or x.get("superluminal_metrics"))
    high_exotic_count = sum(1 for x in celestial if x.get("primary_class") == "EXOTIC_HIGH_PRIORITY")

    counts = {
        "celestial_total": len(celestial),
        "high_exotic": high_exotic_count,
        "superluminal_total": max(superluminal_count, len(sl_dossiers)),
        "exoplanets_total": len(exoplanets),
        "exo_dossiers_total": len(exo_dossiers),
        "sl_dossiers_total": len(sl_dossiers),
        "papers_total": len(papers),
        "total_inspections": int((reg.get("meta") or {}).get("total_inspections") or 0),
        "handoffs_total": len(wf.get("handoff_history") or []),
    }

    # 1. Fast real-time polling packet (< 80 KB)
    live_state = {
        "updated_at_utc": now_utc,
        "meta": reg.get("meta") or {},
        "counts": counts,
        "online_agents": online_agents,
        "cross_site_workflow": {
            "cycle_count": int(wf.get("cycle_count") or 0),
            "last_run_utc": wf.get("last_run_utc"),
            "queue_1_to_2": (wf.get("queue_1_to_2") or [])[:25],
            "queue_2_to_3": (wf.get("queue_2_to_3") or [])[:25],
            "feedback_3_to_1_count": len(wf.get("feedback_3_to_1") or {}),
            "handoff_history": (wf.get("handoff_history") or [])[:60],
        },
        "site_telemetry": reg.get("site_telemetry") or {},
        "activity_stream": (reg.get("activity_stream") or [])[:60],
    }
    p_live = DOCS_DIR / "live_state.json"
    p_live.write_text(json.dumps(live_state, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # 2. Site 2 unified catalog.json
    catalog_payload: dict[str, Any] = {
        "updated_at_utc": now_utc,
        "meta": reg.get("meta") or {},
        "counts": counts,
        "online_agents": online_agents,
        "cross_site_workflow": live_state["cross_site_workflow"],
        "site_telemetry": reg.get("site_telemetry") or {},
        "activity_stream": (reg.get("activity_stream") or [])[:180],
        "agent_live_snapshot": (reg.get("activity_stream") or [])[:25],
        "ai_evolution": reg.get("ai_evolution") or {"latest_report": {}, "history": []},
        "institution_counts": inst_sorted,
        "celestial_objects": celestial,
        "exoplanet_candidates": exoplanets,
        "literature_papers": papers,
    }
    p_cat = DOCS_DIR / "catalog.json"
    p_cat.write_text(json.dumps(catalog_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # 3. Site 1 exoplanet_data.json
    exo_handoffs = [
        h for h in (wf.get("handoff_history") or [])
        if h.get("from_site") == "Site 1" or h.get("to_site") == "Site 1"
    ][:60]
    exo_payload = {
        "updated_at_utc": now_utc,
        "counts": counts,
        "online_agent": online_agents.get("site1_exoplanet") or {},
        "queue_1_to_2": (wf.get("queue_1_to_2") or [])[:25],
        "feedback_3_to_1": wf.get("feedback_3_to_1") or {},
        "handoffs": exo_handoffs,
        "exoplanet_candidates": exoplanets,
        "exoplanet_dossiers": exo_dossiers,
    }
    p_exo = DOCS_DIR / "exoplanet_data.json"
    p_exo.write_text(json.dumps(exo_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # 4. Site 3 superluminal_data.json
    sl_handoffs = [
        h for h in (wf.get("handoff_history") or [])
        if h.get("from_site") == "Site 3" or h.get("to_site") == "Site 3"
    ][:60]
    sl_payload = {
        "updated_at_utc": now_utc,
        "counts": counts,
        "online_agent": online_agents.get("site3_superluminal") or {},
        "queue_2_to_3": (wf.get("queue_2_to_3") or [])[:25],
        "handoffs": sl_handoffs,
        "superluminal_dossiers": sl_dossiers,
        "institution_counts": inst_sorted,
        "literature_papers": papers,
    }
    p_sl = DOCS_DIR / "superluminal_data.json"
    p_sl.write_text(json.dumps(sl_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    return {
        "live_state": p_live,
        "catalog": p_cat,
        "exoplanet_data": p_exo,
        "superluminal_data": p_sl,
    }


def build_static_catalog(seed_local: bool = False) -> Path:
    return build_all_online_sites(seed_local=seed_local)["catalog"]


if __name__ == "__main__":
    out = build_all_online_sites(seed_local=False)
    for k, p in out.items():
        print(f"Built {k}: {p} ({p.stat().st_size / 1024:.1f} KB)")
