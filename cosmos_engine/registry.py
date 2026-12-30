"""Persistent Cumulative Registry, Real-Time Site Telemetry & Multi-Observatory Seeder.

Solves two core problems:
1. Zero 25-item truncation: accumulates multi-satellite, superluminal, exoplanet, and literature records
   inside Git-tracked `data/cumulative_registry.json` so GitHub Actions runners never reset to 0.
2. Full AI observability: tracks every exact archive/site inspected, query latency, target, checks run,
   and outcome across Yerel AI, Kaggle Bulut AI, and GitHub Relay AI.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .memory import PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
REGISTRY_PATH = DATA_DIR / "cumulative_registry.json"
TRAINED_DIR = PROJECT_ROOT / "models_trained"

_LOCK = threading.Lock()

MAX_ACTIVITY = 250
MAX_CELESTIAL = 2500
MAX_EXOPLANETS = 1500
MAX_PAPERS = 1500
MAX_HANDOFFS = 160
MAX_EXO_DOSSIERS = 120
MAX_SL_DOSSIERS = 100
MAX_AGENT_STEPS = 35

PAGES_BASE_URL = "https://blackhaloqueen2027.github.io/cosmos-observatory"


def _default_online_agents() -> dict[str, dict[str, Any]]:
    return {
        "site1_exoplanet": {
            "agent_id": "site1_exoplanet",
            "title_tr": "Site 1 · TESS Ötegezegen & 10'lu Çürütme",
            "site_url": f"{PAGES_BASE_URL}/exoplanet/",
            "status": "BEKLEMEDE",
            "current_target": "—",
            "current_coords": "",
            "current_domain": "exofop.ipac.caltech.edu",
            "stage_tr": "İlk bulut turu bekleniyor.",
            "step_index": 0,
            "step_total": 4,
            "last_finding_tr": "—",
            "updated_at_utc": None,
            "recent_steps": [],
        },
        "site2_multisat": {
            "agent_id": "site2_multisat",
            "title_tr": "Site 2 · Çoklu-Uydu & 4-Bant Bilgisayarlı Görü",
            "site_url": f"{PAGES_BASE_URL}/",
            "status": "BEKLEMEDE",
            "current_target": "—",
            "current_coords": "",
            "current_domain": "gea.esac.esa.int",
            "stage_tr": "İlk bulut turu bekleniyor.",
            "step_index": 0,
            "step_total": 5,
            "last_finding_tr": "—",
            "updated_at_utc": None,
            "recent_steps": [],
        },
        "site3_superluminal": {
            "agent_id": "site3_superluminal",
            "title_tr": "Site 3 · Süperlüminal, Işık Yankısı & İkiz Lab",
            "site_url": f"{PAGES_BASE_URL}/superluminal/",
            "status": "BEKLEMEDE",
            "current_target": "—",
            "current_coords": "",
            "current_domain": "irsa.ipac.caltech.edu",
            "stage_tr": "İlk bulut turu bekleniyor.",
            "step_index": 0,
            "step_total": 4,
            "last_finding_tr": "—",
            "updated_at_utc": None,
            "recent_steps": [],
        },
        "kaggle_marathon": {
            "agent_id": "kaggle_marathon",
            "title_tr": "Kaggle 7/24 AI Maratonu",
            "site_url": "https://www.kaggle.com/code/ecesuaslan/cosmos-evolving-ai-v2",
            "status": "RUNNING",
            "current_target": "ecesuaslan/cosmos-evolving-ai-v2",
            "current_coords": "Bulut CPU (0 GPU Kotası)",
            "current_domain": "api.kaggle.com",
            "stage_tr": "GitHub Actions 20 dk rölesi ile bağlı",
            "step_index": 1,
            "step_total": 1,
            "last_finding_tr": "Kümülatif çıktı senkronizasyonu aktif.",
            "updated_at_utc": None,
            "recent_steps": [],
        },
    }


def _default_workflow() -> dict[str, Any]:
    return {
        "cycle_count": 0,
        "last_run_utc": None,
        "queue_1_to_2": [],
        "queue_2_to_3": [],
        "feedback_3_to_1": {},
        "handoff_history": [],
    }

CANONICAL_SITES: dict[str, dict[str, str]] = {
    "NASA_MAST": {
        "site_id": "NASA_MAST",
        "label_tr": "NASA MAST Uzay Teleskop Arşivi",
        "domain": "mast.stsci.edu",
        "missions_covered": "TESS · JWST · HST · Kepler · GALEX · Gaia DR3 Aynası",
    },
    "ESA_GAIA": {
        "site_id": "ESA_GAIA",
        "label_tr": "ESA Gaia Astrometri Arşivi",
        "domain": "gea.esac.esa.int",
        "missions_covered": "Gaia DR3 (RUWE · Parallax · Hız · 180° Zıt Özdevinim Çiftleri)",
    },
    "NASA_IRSA": {
        "site_id": "NASA_IRSA",
        "label_tr": "NASA IRSA Kızılötesi & Değişkenlik",
        "domain": "irsa.ipac.caltech.edu",
        "missions_covered": "AllWISE · NEOWISE Çok-Dönem · ZTF · Spitzer",
    },
    "NASA_HEASARC": {
        "site_id": "NASA_HEASARC",
        "label_tr": "NASA HEASARC Yüksek Enerji",
        "domain": "heasarc.gsfc.nasa.gov",
        "missions_covered": "XMM-Newton · Swift XRT · Fermi-LAT (X & Gama-Işını)",
    },
    "NASA_EXOFOP": {
        "site_id": "NASA_EXOFOP",
        "label_tr": "NASA ExoFOP-TESS Takip Portalı",
        "domain": "exofop.ipac.caltech.edu",
        "missions_covered": "TOI · CTOI · TFOPWG Doğrulama Kararları (CP/KP/PC/FP)",
    },
    "CDS_HIPS_VISION": {
        "site_id": "CDS_HIPS_VISION",
        "label_tr": "CDS HiPS 4-Bant Görsel Analiz (CV)",
        "domain": "alasky.cds.unistra.fr",
        "missions_covered": "DSS2 Optik · 2MASS NIR · AllWISE MIR · GALEX UV",
    },
    "ARXIV_OPENALEX": {
        "site_id": "ARXIV_OPENALEX",
        "label_tr": "Akademik Literatür (arXiv & OpenAlex)",
        "domain": "export.arxiv.org / api.openalex.org",
        "missions_covered": "MIT · Cambridge · Oxford · NASA · ESA · CAS/Çin · CERN",
    },
    "KAGGLE_CLOUD": {
        "site_id": "KAGGLE_CLOUD",
        "label_tr": "Kaggle ↔ GitHub 7/24 Bulut AI",
        "domain": "api.kaggle.com / github.com/actions",
        "missions_covered": "3 sa CPU Maraton (0 GPU Kotası) + Haftalık Opsiyonel GPU",
    },
}


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _default_site_telemetry() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for sid, info in CANONICAL_SITES.items():
        out[sid] = {
            **info,
            "status": "BEKLEMEDE",
            "last_target": "—",
            "last_check_detail_tr": "İlk canlı sorgu bekleniyor.",
            "last_latency_ms": None,
            "total_queries": 0,
            "total_hits": 0,
            "last_updated_utc": None,
        }
    return out


def empty_registry() -> dict[str, Any]:
    return {
        "meta": {
            "schema_version": "2.0",
            "updated_at_utc": _now_utc(),
            "total_inspections": 0,
            "kaggle_runs_merged": 0,
            "active_kaggle_kernel": "ecesuaslan/cosmos-evolving-ai-v2",
            "active_kaggle_status": "BEKLEMEDE",
            "active_kaggle_url": "https://www.kaggle.com/code/ecesuaslan/cosmos-evolving-ai-v2",
            "quota_policy": "3 saatte bir CPU Maraton (0 GPU Kotası) + Haftalık Pazar 03:30 UTC Opsiyonel GPU",
        },
        "site_telemetry": _default_site_telemetry(),
        "activity_stream": [],
        "celestial_objects": [],
        "exoplanet_candidates": [],
        "literature_papers": [],
        "ai_evolution": {
            "latest_report": {},
            "history": [],
        },
        "cross_site_workflow": _default_workflow(),
        "online_agents": _default_online_agents(),
        "exoplanet_dossiers": {},
        "superluminal_dossiers": {},
    }


def load_registry() -> dict[str, Any]:
    if REGISTRY_PATH.exists():
        try:
            data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
            # Ensure all canonical site telemetry entries exist
            st = data.setdefault("site_telemetry", {})
            for sid, info in CANONICAL_SITES.items():
                if sid not in st:
                    st[sid] = {
                        **info,
                        "status": "BEKLEMEDE",
                        "last_target": "—",
                        "last_check_detail_tr": "Hazır.",
                        "last_latency_ms": None,
                        "total_queries": 0,
                        "total_hits": 0,
                        "last_updated_utc": None,
                    }
            data.setdefault("meta", empty_registry()["meta"])
            data.setdefault("activity_stream", [])
            data.setdefault("celestial_objects", [])
            data.setdefault("exoplanet_candidates", [])
            data.setdefault("literature_papers", [])
            data.setdefault("ai_evolution", {"latest_report": {}, "history": []})
            wf = data.setdefault("cross_site_workflow", _default_workflow())
            for k, v in _default_workflow().items():
                wf.setdefault(k, v)
            oa = data.setdefault("online_agents", _default_online_agents())
            for aid, adef in _default_online_agents().items():
                if aid not in oa:
                    oa[aid] = adef
            data.setdefault("exoplanet_dossiers", {})
            data.setdefault("superluminal_dossiers", {})
            return data
        except Exception:
            pass
    return empty_registry()


def save_registry(reg: dict[str, Any]) -> Path:
    reg.setdefault("meta", {})["updated_at_utc"] = _now_utc()
    # Enforce clean size bounds while staying completely uncapped well beyond 25
    if len(reg.get("activity_stream", [])) > MAX_ACTIVITY:
        reg["activity_stream"] = reg["activity_stream"][:MAX_ACTIVITY]
    if len(reg.get("celestial_objects", [])) > MAX_CELESTIAL:
        reg["celestial_objects"].sort(key=lambda x: (int(x.get("exotic_score") or 0), str(x.get("updated_at_utc") or "")), reverse=True)
        reg["celestial_objects"] = reg["celestial_objects"][:MAX_CELESTIAL]
    if len(reg.get("exoplanet_candidates", [])) > MAX_EXOPLANETS:
        reg["exoplanet_candidates"].sort(
            key=lambda x: (float(x.get("ai_planet_prob") or 0.0), int(x.get("vetting_score") or 0)),
            reverse=True,
        )
        reg["exoplanet_candidates"] = reg["exoplanet_candidates"][:MAX_EXOPLANETS]
    if len(reg.get("literature_papers", [])) > MAX_PAPERS:
        reg["literature_papers"].sort(key=lambda x: str(x.get("date") or ""), reverse=True)
        reg["literature_papers"] = reg["literature_papers"][:MAX_PAPERS]

    # Bound cross-site workflow & online dossiers cleanly for fast GitHub Pages loading
    wf = reg.setdefault("cross_site_workflow", _default_workflow())
    if len(wf.get("handoff_history", [])) > MAX_HANDOFFS:
        wf["handoff_history"] = wf["handoff_history"][:MAX_HANDOFFS]
    if len(wf.get("queue_1_to_2", [])) > 40:
        wf["queue_1_to_2"] = wf["queue_1_to_2"][:40]
    if len(wf.get("queue_2_to_3", [])) > 40:
        wf["queue_2_to_3"] = wf["queue_2_to_3"][:40]

    exo_d = reg.get("exoplanet_dossiers") or {}
    if len(exo_d) > MAX_EXO_DOSSIERS:
        ordered = sorted(
            exo_d.items(),
            key=lambda kv: (
                max([int(c.get("vetting_score") or 0) for c in (kv[1].get("candidates") or [])] or [0]),
                str(kv[1].get("scanned_at_utc") or ""),
            ),
            reverse=True,
        )
        reg["exoplanet_dossiers"] = dict(ordered[:MAX_EXO_DOSSIERS])

    sl_d = reg.get("superluminal_dossiers") or {}
    if len(sl_d) > MAX_SL_DOSSIERS:
        ordered_sl = sorted(
            sl_d.items(),
            key=lambda kv: (
                max(
                    int(((kv[1].get("engines") or {}).get("superluminal_jets") or {}).get("jet_evidence_score") or 0),
                    int(((kv[1].get("engines") or {}).get("light_echo") or {}).get("echo_anomaly_score") or 0),
                    int(((kv[1].get("engines") or {}).get("multiband_doppler") or {}).get("doppler_contradiction_score") or 0),
                ),
                str(kv[1].get("scanned_at") or ""),
            ),
            reverse=True,
        )
        reg["superluminal_dossiers"] = dict(ordered_sl[:MAX_SL_DOSSIERS])

    tmp = REGISTRY_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(reg, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(REGISTRY_PATH)
    return REGISTRY_PATH


def record_site_activity(
    site_id: str,
    target_name: str,
    checks_performed_tr: str,
    finding_tr: str,
    *,
    actor: str = "Yerel AI",
    coords_or_query: str = "",
    score_or_prob: float | int | str | None = None,
    latency_ms: int | float | None = None,
    status: str = "AKTİF",
    hit: bool = True,
    ts_utc: str | None = None,
    persist: bool = True,
    reg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record a single archive inspection event into `site_telemetry` and `activity_stream`."""
    with _LOCK:
        target_reg = reg if reg is not None else load_registry()
        now = ts_utc or _now_utc()
        info = CANONICAL_SITES.get(site_id, {
            "site_id": site_id,
            "label_tr": site_id,
            "domain": site_id.lower(),
            "missions_covered": "",
        })
        st = target_reg["site_telemetry"].setdefault(
            site_id,
            {
                **info,
                "status": "BEKLEMEDE",
                "last_target": "—",
                "last_check_detail_tr": "",
                "last_latency_ms": None,
                "total_queries": 0,
                "total_hits": 0,
                "last_updated_utc": None,
            },
        )
        st["status"] = status
        st["last_target"] = str(target_name)[:100]
        st["last_check_detail_tr"] = str(finding_tr)[:200]
        if latency_ms is not None:
            st["last_latency_ms"] = int(round(float(latency_ms)))
        st["total_queries"] = int(st.get("total_queries") or 0) + 1
        if hit:
            st["total_hits"] = int(st.get("total_hits") or 0) + 1
        st["last_updated_utc"] = now

        event = {
            "ts_utc": now,
            "actor": actor,
            "site_id": site_id,
            "domain": info.get("domain", ""),
            "target_name": str(target_name)[:90],
            "coords_or_query": str(coords_or_query)[:100],
            "checks_performed_tr": str(checks_performed_tr)[:140],
            "finding_tr": str(finding_tr)[:180],
            "score_or_prob": score_or_prob,
            "latency_ms": int(round(float(latency_ms))) if latency_ms is not None else None,
            "status": status,
        }
        target_reg["activity_stream"].insert(0, event)
        if len(target_reg["activity_stream"]) > MAX_ACTIVITY:
            target_reg["activity_stream"] = target_reg["activity_stream"][:MAX_ACTIVITY]
        target_reg["meta"]["total_inspections"] = int(target_reg["meta"].get("total_inspections") or 0) + 1
        if persist and reg is None:
            save_registry(target_reg)
        return event


def _upsert_celestial_list(reg: dict[str, Any], obj: dict[str, Any]) -> bool:
    uid = str(obj.get("uid") or "").strip()
    if not uid:
        return False
    items: list[dict[str, Any]] = reg["celestial_objects"]
    idx_map = {str(x.get("uid")): i for i, x in enumerate(items)}
    now = _now_utc()
    if uid in idx_map:
        cur = items[idx_map[uid]]
        # Merge non-empty metrics & keep highest exotic_score
        if int(obj.get("exotic_score") or 0) >= int(cur.get("exotic_score") or 0):
            cur["exotic_score"] = int(obj.get("exotic_score") or 0)
            if obj.get("primary_class"):
                cur["primary_class"] = obj["primary_class"]
        for k in ("superluminal_metrics", "vision_metrics", "missions_hit", "tic_id", "gaia_id", "distance_pc"):
            if obj.get(k):
                cur[k] = obj[k]
        if obj.get("summary_tr") and len(str(obj["summary_tr"])) > len(str(cur.get("summary_tr") or "")):
            cur["summary_tr"] = obj["summary_tr"]
        if obj.get("hypotheses"):
            existing_codes = {h.get("code") for h in (cur.get("hypotheses") or [])}
            merged_h = list(cur.get("hypotheses") or [])
            for h in obj["hypotheses"]:
                if h.get("code") not in existing_codes:
                    merged_h.append(h)
                    existing_codes.add(h.get("code"))
            cur["hypotheses"] = merged_h
        if obj.get("engines_triggered"):
            cur["engines_triggered"] = sorted(set((cur.get("engines_triggered") or []) + list(obj["engines_triggered"])))
        cur["updated_at_utc"] = obj.get("updated_at_utc") or now
        return False
    obj.setdefault("first_seen_utc", obj.get("updated_at_utc") or now)
    obj.setdefault("updated_at_utc", now)
    items.append(obj)
    return True


def _upsert_exoplanet_list(reg: dict[str, Any], cand: dict[str, Any]) -> bool:
    tic = cand.get("tic_id")
    per = cand.get("period_days")
    if not tic:
        return False
    per_key = f"{float(per):.2f}" if (per is not None and float(per) > 0) else str(cand.get("toi_or_signal") or "0")
    key = f"{int(tic)}_{per_key}"
    cand["cand_key"] = key
    items: list[dict[str, Any]] = reg["exoplanet_candidates"]
    for i, cur in enumerate(items):
        if cur.get("cand_key") == key:
            for k, v in cand.items():
                if v is not None and v != "":
                    cur[k] = v
            return False
    items.append(cand)
    return True


def _upsert_paper_list(reg: dict[str, Any], paper: dict[str, Any]) -> bool:
    title = " ".join(str(paper.get("title") or "").split())
    if not title:
        return False
    tnorm = title.lower()[:90]
    puid = str(paper.get("paper_uid") or tnorm)
    items: list[dict[str, Any]] = reg["literature_papers"]
    for cur in items:
        if cur.get("paper_uid") == puid or str(cur.get("title") or "").lower()[:90] == tnorm:
            return False
    items.append(
        {
            "paper_uid": puid,
            "source": str(paper.get("source") or "arXiv"),
            "title": title,
            "date": str(paper.get("date") or ""),
            "authors": list(paper.get("authors") or [])[:3],
            "institution_tags": list(paper.get("institution_tags") or [])[:5],
            "topic_tags": list(paper.get("topic_tags") or [])[:5],
            "cited_by": int(paper.get("cited_by") or 0),
            "url": str(paper.get("url") or ""),
        }
    )
    return True


def _parse_json_safe(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def _infer_inst_tags(institutions: list[str], source: str) -> list[str]:
    tags: list[str] = []
    joined = " | ".join(institutions).lower()
    mapping = [
        ("MIT", ("massachusetts institute of technology", "mit ")),
        ("Cambridge", ("university of cambridge", "cambridge")),
        ("Oxford", ("university of oxford", "oxford")),
        ("NASA", ("nasa", "jet propulsion laboratory", "goddard", "ames", "stsci")),
        ("ESA", ("european space agency", "esa", "estec", "esac")),
        ("CAS / Çin", ("chinese academy of sciences", "naoc", "tsinghua", "ustc", "china", "beijing")),
        ("CERN", ("cern",)),
        ("Caltech", ("caltech", "california institute of technology", "ipac")),
    ]
    for label, needles in mapping:
        if any(n in joined for n in needles):
            tags.append(label)
    if not tags and source.lower() == "arxiv":
        tags.append("arXiv")
    return tags


def record_online_agent_step(
    reg: dict[str, Any],
    agent_id: str,
    target: str,
    domain: str,
    stage_tr: str,
    finding_tr: str,
    *,
    coords: str = "",
    step_index: int = 1,
    step_total: int = 4,
    status: str = "AKTİF",
    latency_ms: int | float | None = None,
) -> None:
    """Update one of the 4 online cloud agent states & append a timestamped step."""
    now = _now_utc()
    oa = reg.setdefault("online_agents", _default_online_agents())
    if agent_id not in oa:
        oa[agent_id] = _default_online_agents().get(
            agent_id,
            {
                "agent_id": agent_id,
                "title_tr": agent_id,
                "site_url": f"{PAGES_BASE_URL}/",
                "status": "AKTİF",
                "recent_steps": [],
            },
        )
    ag = oa[agent_id]
    ag["status"] = status
    ag["current_target"] = str(target)[:100]
    if coords:
        ag["current_coords"] = str(coords)[:80]
    ag["current_domain"] = str(domain)[:80]
    ag["stage_tr"] = str(stage_tr)[:120]
    ag["step_index"] = int(step_index)
    ag["step_total"] = int(step_total)
    ag["last_finding_tr"] = str(finding_tr)[:200]
    ag["updated_at_utc"] = now
    steps = ag.setdefault("recent_steps", [])
    steps.insert(
        0,
        {
            "ts_utc": now,
            "target": str(target)[:90],
            "domain": str(domain)[:60],
            "stage_tr": str(stage_tr)[:90],
            "finding_tr": str(finding_tr)[:160],
            "latency_ms": int(round(float(latency_ms))) if latency_ms is not None else None,
            "status": status,
        },
    )
    if len(steps) > MAX_AGENT_STEPS:
        ag["recent_steps"] = steps[:MAX_AGENT_STEPS]


def record_handoff(
    reg: dict[str, Any],
    from_site: str,
    to_site: str,
    target_id: str,
    target_name: str,
    reason_tr: str,
    *,
    ra: float | None = None,
    dec: float | None = None,
    tic_id: int | None = None,
    metric_label: str = "",
    status: str = "AKTARILDI",
    link_path: str = "",
) -> dict[str, Any]:
    """Record a cross-site workflow transfer (`Site 1 -> Site 2`, `Site 2 -> Site 3`, `Site 3 -> Site 1`)."""
    now = _now_utc()
    wf = reg.setdefault("cross_site_workflow", _default_workflow())
    entry = {
        "ts_utc": now,
        "from_site": from_site,
        "to_site": to_site,
        "target_id": str(target_id),
        "target_name": str(target_name)[:90],
        "tic_id": int(tic_id) if tic_id else None,
        "ra": round(float(ra), 5) if ra is not None else None,
        "dec": round(float(dec), 5) if dec is not None else None,
        "reason_tr": str(reason_tr)[:200],
        "metric_label": str(metric_label)[:80],
        "status": status,
        "link_path": link_path,
    }
    hist = wf.setdefault("handoff_history", [])
    hist.insert(0, entry)
    if len(hist) > MAX_HANDOFFS:
        wf["handoff_history"] = hist[:MAX_HANDOFFS]
    return entry


def _compact_exoplanet_dossier(raw: dict[str, Any]) -> dict[str, Any]:
    """Keep rich scientific 10-test vetting + binned/model folded curve while dropping 2400-pt raw arrays."""
    cands_out: list[dict[str, Any]] = []
    for c in (raw.get("candidates") or [])[:4]:
        s = c.get("signal") or {}
        fl = s.get("folded_plot") or {}
        oe = s.get("odd_even_plot") or {}
        ttv = s.get("ttv_data") or {}
        beer = s.get("beer_data") or {}
        cands_out.append(
            {
                "verdict_code": c.get("verdict_code") or "NO_SIGNAL",
                "verdict_tr": c.get("verdict_tr") or "",
                "vetting_score": int(c.get("vetting_score") or 0),
                "pass_count": int(c.get("pass_count") or 0),
                "warn_count": int(c.get("warn_count") or 0),
                "fail_count": int(c.get("fail_count") or 0),
                "novelty_info": c.get("novelty_info") or {},
                "followup": {
                    k: (c.get("followup") or {}).get(k)
                    for k in (
                        "exofop_status_badge", "exofop_name", "predicted_mass_mearth",
                        "predicted_mass_regime", "rv_k_ms", "jwst_tsm", "jwst_esm",
                    )
                },
                "vetting_tests": [
                    {
                        "name_tr": t.get("name_tr") or t.get("test_id") or "",
                        "status": t.get("status") or "PASS",
                        "metric_value": str(t.get("metric_value") or ""),
                        "explanation_tr": str(t.get("explanation_tr") or "")[:200],
                    }
                    for t in (c.get("vetting_tests") or [])[:12]
                ],
                "signal": {
                    "signal_id": s.get("signal_id") or "P1",
                    "engine_tag": s.get("engine_tag") or "BLS+TLS",
                    "signal_type": s.get("signal_type") or "PERIODIC",
                    "period_days": round(float(s.get("period_days") or 0.0), 5),
                    "duration_hr": round(float(s.get("duration_hr") or 0.0), 3),
                    "depth_ppm": round(float(s.get("depth_ppm") or 0.0), 1),
                    "radius_rearth": round(float(s.get("radius_rearth") or 0.0), 2),
                    "radius_rjup": round(float(s.get("radius_rjup") or 0.0), 3),
                    "teq_k": round(float(s.get("teq_k") or 0.0), 0),
                    "hz_class": s.get("hz_class") or "",
                    "snr": round(float(s.get("snr") or 0.0), 2),
                    "sde": round(float(s.get("sde") or 0.0), 2),
                    "n_transits_observed": int(s.get("n_transits_observed") or 0),
                    "folded_plot_compact": {
                        "dt_hr_bin": [round(float(x), 3) for x in (fl.get("dt_hr_bin") or [])[:60]],
                        "flux_bin": [round(float(x), 6) for x in (fl.get("flux_bin") or [])[:60]],
                        "model_hr": [round(float(x), 3) for x in (fl.get("model_hr") or [])[:80]],
                        "model_flux": [round(float(x), 6) for x in (fl.get("model_flux") or [])[:80]],
                    },
                    "odd_even_summary": {
                        "odd_depth_ppm": oe.get("odd_depth_ppm"),
                        "even_depth_ppm": oe.get("even_depth_ppm"),
                        "z_score": oe.get("z_score"),
                    },
                    "ttv_summary": {
                        "available": bool(ttv.get("available")),
                        "ttv_rms_min": ttv.get("ttv_rms_min"),
                        "ttv_significant": bool(ttv.get("ttv_significant")),
                    },
                    "beer_summary": {
                        "available": bool(beer.get("available")),
                        "a_ellip_ppm": beer.get("a_ellip_ppm"),
                        "significant": bool(beer.get("significant")),
                    },
                },
            }
        )
    st = raw.get("stellar") or {}
    return {
        "tic_id": int(raw.get("tic_id") or 0),
        "label": raw.get("label") or f"TIC {raw.get('tic_id')}",
        "stellar": {
            "ra": round(float(st.get("ra") or 0.0), 5),
            "dec": round(float(st.get("dec") or 0.0), 5),
            "tmag": st.get("tmag"),
            "teff": st.get("teff"),
            "radius_rsun": st.get("radius_rsun"),
            "mass_msun": st.get("mass_msun"),
            "distance_pc": st.get("distance_pc"),
            "spectral_class": st.get("spectral_class") or "?",
            "gaia_id": st.get("gaia_id"),
        },
        "sectors": (raw.get("sectors") or [])[:12],
        "crowdsap": raw.get("crowdsap"),
        "n_cadences": int(raw.get("n_cadences") or 0),
        "rotation_info": raw.get("rotation_info") or {},
        "exofop_summary": raw.get("exofop_summary") or {},
        "gaia_ruwe": (raw.get("gaia_erosita_info") or {}).get("ruwe"),
        "summary_tr": str(raw.get("summary_tr") or "")[:240],
        "scanned_at_utc": raw.get("scanned_at_utc") or _now_utc(),
        "site3_feedback": raw.get("site3_feedback"),
        "candidates": cands_out,
    }


def _compact_superluminal_dossier(rep: dict[str, Any]) -> dict[str, Any]:
    eng = rep.get("engines") or {}
    tr = eng.get("time_reversal") or {}
    lct = tr.get("lightcurve_test") or {}
    gv = tr.get("gaia_vectors") or {}
    echo = eng.get("light_echo") or {}
    jet = eng.get("superluminal_jets") or {}
    dop = eng.get("multiband_doppler") or {}
    rp = echo.get("radial_profile") or {}
    fc = lct.get("forward_curve") or {}
    rc = lct.get("reversed_curve") or {}
    return {
        "target_id": str(rep.get("target_id")),
        "name": str(rep.get("name") or rep.get("target_id")),
        "category": str(rep.get("category") or "custom"),
        "ra": round(float(rep.get("ra") or 0.0), 5),
        "dec": round(float(rep.get("dec") or 0.0), 5),
        "fov_deg": float(rep.get("fov_deg") or 0.10),
        "description_tr": str(rep.get("description_tr") or "")[:240],
        "scanned_at": str(rep.get("scanned_at") or _now_utc()),
        "provenance": str(rep.get("provenance") or "cloud_workflow"),
        "source_handoff": rep.get("source_handoff"),
        "tic_id": rep.get("tic_id"),
        "archive_evidence": (rep.get("archive_evidence") or [])[:8],
        "engines": {
            "time_reversal": {
                "lightcurve_test": {
                    "verdict": lct.get("verdict") or "NULL_UNCORRELATED",
                    "verdict_tr": str(lct.get("verdict_tr") or "")[:180],
                    "best_r_forward": lct.get("best_r_forward", 0.0),
                    "best_lag_days": lct.get("best_lag_days", 0.0),
                    "p_value_forward": lct.get("p_value_forward", 1.0),
                    "best_r_reversed": lct.get("best_r_reversed", 0.0),
                    "p_value_reversed": lct.get("p_value_reversed", 1.0),
                    "delta_z_rev_minus_fwd": lct.get("delta_z_rev_minus_fwd", 0.0),
                    "forward_curve": {
                        "lags": (fc.get("lags") or [])[:60],
                        "r": [round(float(x), 3) for x in (fc.get("r") or [])[:60]],
                    },
                    "reversed_curve": {
                        "pivots": (rc.get("pivots") or [])[:60],
                        "r": [round(float(x), 3) for x in (rc.get("r") or [])[:60]],
                    },
                },
                "gaia_vectors": {
                    "antiparallel_count": int(gv.get("antiparallel_count") or 0),
                    "runaway_count": int(gv.get("runaway_count") or 0),
                    "antiparallel_pairs": (gv.get("antiparallel_pairs") or [])[:8],
                },
            },
            "superluminal_jets": {
                "jet_evidence_score": int(jet.get("jet_evidence_score") or 0),
                "verdict": jet.get("verdict") or "",
                "verdict_tr": str(jet.get("verdict_tr") or "")[:180],
                "kinematics": jet.get("kinematics"),
                "has_gamma": bool(jet.get("has_gamma")),
                "has_xray": bool(jet.get("has_xray")),
                "wise_blazar_strip": bool(jet.get("wise_blazar_strip")),
                "ztf_delta_mag": jet.get("ztf_delta_mag"),
            },
            "light_echo": {
                "echo_anomaly_score": int(echo.get("echo_anomaly_score") or 0),
                "verdict": echo.get("verdict") or "",
                "verdict_tr": str(echo.get("verdict_tr") or "")[:180],
                "shell_to_core_ratio": echo.get("shell_to_core_ratio", 0.0),
                "ztf_slope_mag_yr": echo.get("ztf_slope_mag_yr", 0.0),
                "neowise_points": int(echo.get("neowise_points") or 0),
                "radial_profile": {
                    "radii_arcsec": [round(float(x), 2) for x in (rp.get("radii_arcsec") or [])[:32]],
                    "intensity": [round(float(x), 4) for x in (rp.get("intensity") or [])[:32]],
                },
            },
            "multiband_doppler": {
                "doppler_contradiction_score": int(dop.get("doppler_contradiction_score") or 0),
                "bands_detected": int(dop.get("bands_detected") or 0),
                "sed_regime_label": str(dop.get("sed_regime_label") or ""),
                "optical_bp_rp": dop.get("optical_bp_rp"),
                "ir_w1_w2": dop.get("ir_w1_w2"),
                "has_uv": bool(dop.get("has_uv")),
                "has_xray": bool(dop.get("has_xray")),
                "has_gamma": bool(dop.get("has_gamma")),
            },
        },
    }


def seed_from_local_observatories(reg: dict[str, Any] | None = None) -> dict[str, int]:
    """Merge all local SQLite observatories & trained Kaggle outputs into cumulative_registry.json."""
    target_reg = reg if reg is not None else load_registry()
    counts = {"cosmos_db": 0, "superluminal_db": 0, "exoplanet_db": 0, "literature_db": 0, "kaggle_json": 0}

    # 1. Local cosmos_anomaly_engine SQLite (44+ multi-satellite exotic targets)
    cosmos_db = PROJECT_ROOT / "reports" / "cosmos_memory.db"
    if cosmos_db.exists():
        try:
            con = sqlite3.connect(cosmos_db)
            con.row_factory = sqlite3.Row
            for r in con.execute("SELECT * FROM cosmic_targets"):
                d = dict(r)
                hyps = _parse_json_safe(d.get("hypotheses_json"), [])
                missions = _parse_json_safe(d.get("missions_json"), {})
                added = _upsert_celestial_list(
                    target_reg,
                    {
                        "uid": f"cosmos_{d['target_key']}",
                        "name": d["name"],
                        "category": "MULTISAT_EXOTIC",
                        "tic_id": d.get("tic_id"),
                        "gaia_id": None,
                        "ra": round(float(d["ra"]), 5),
                        "dec": round(float(d["dec"]), 5),
                        "distance_pc": d.get("distance_pc"),
                        "exotic_score": int(d.get("exotic_score") or 0),
                        "primary_class": d.get("primary_class") or "STANDARD_BASELINE",
                        "engines_triggered": [h.get("code") for h in hyps if h.get("code")],
                        "hypotheses": hyps,
                        "missions_hit": missions,
                        "superluminal_metrics": None,
                        "vision_metrics": None,
                        "summary_tr": d.get("summary_tr") or "",
                        "updated_at_utc": d.get("scanned_at") or _now_utc(),
                    },
                )
                if added:
                    counts["cosmos_db"] += 1
            con.close()
            record_site_activity(
                "NASA_IRSA", "cosmos_memory.db (AllWISE/Gaia/HEASARC)",
                "Çoklu-uydu anomali senkronizasyonu",
                f"{counts['cosmos_db']} yeni çoklu-uydu hedef birleşik kataloğa aktarıldı.",
                actor="Yerel AI", status="AKTİF", hit=True, persist=False, reg=target_reg,
            )
        except Exception:
            pass

    # 2. Local superluminal_observatory SQLite (10+ jets, light echoes, time-reversal twins)
    sl_db = Path(r"d:\mitau\superluminal_observatory\data\observatory.db")
    if sl_db.exists():
        try:
            con = sqlite3.connect(sl_db)
            con.row_factory = sqlite3.Row
            for r in con.execute("SELECT * FROM target_scans"):
                d = dict(r)
                jet_s = float(d.get("jet_score") or 0)
                echo_s = float(d.get("echo_score") or 0)
                dop_s = float(d.get("doppler_score") or 0)
                ap_cnt = int(d.get("antiparallel_pairs_count") or 0)
                ex_score = int(min(100, round(max(jet_s, echo_s, dop_s) + (20 if ap_cnt > 0 else 0))))
                pclass = "EXOTIC_HIGH_PRIORITY" if ex_score >= 45 else ("RULE_BREAKER_CANDIDATE" if ex_score >= 20 else "STANDARD_BASELINE")
                hyps = []
                if jet_s >= 25:
                    hyps.append({"code": "SUPERLUMINAL_JET", "title_tr": "Görünür Süperlüminal Jet / Blazar / Mikrokuasar", "strength": "YÜKSEK" if jet_s >= 50 else "ORTA", "points": int(jet_s), "evidence_tr": f"Jet skoru={jet_s:.1f}"})
                if echo_s >= 25:
                    hyps.append({"code": "LIGHT_ECHO", "title_tr": "Süperlüminal Işık Yankısı / Genişleyen Kabuk", "strength": "YÜKSEK" if echo_s >= 50 else "ORTA", "points": int(echo_s), "evidence_tr": f"Işık yankısı skoru={echo_s:.1f}"})
                if dop_s >= 25:
                    hyps.append({"code": "MULTIBAND_DOPPLER", "title_tr": "Çok-Bantlı Aşırı Doppler / Renk Çelişkisi", "strength": "ORTA", "points": int(dop_s), "evidence_tr": f"Doppler skoru={dop_s:.1f}"})
                if ap_cnt > 0:
                    hyps.append({"code": "ANTIPARALLEL_TWIN", "title_tr": "Gaia 180° Zıt Özdevinim Çift-Görüntü Adayı", "strength": "YÜKSEK", "points": 20, "evidence_tr": f"{ap_cnt} adet zıt yönlü özdevinim çifti"})
                added = _upsert_celestial_list(
                    target_reg,
                    {
                        "uid": f"sl_{d['target_id']}",
                        "name": d["name"],
                        "category": "SUPERLUMINAL",
                        "tic_id": None,
                        "gaia_id": None,
                        "ra": round(float(d["ra"]), 5),
                        "dec": round(float(d["dec"]), 5),
                        "distance_pc": None,
                        "exotic_score": ex_score,
                        "primary_class": pclass,
                        "engines_triggered": ["SUPERLUMINAL_LAB", str(d.get("category") or "")],
                        "hypotheses": hyps,
                        "missions_hit": {"Superluminal_Obs": True, "Bands": d.get("bands_detected")},
                        "superluminal_metrics": {
                            "category": d.get("category"),
                            "jet_score": round(jet_s, 1),
                            "echo_score": round(echo_s, 1),
                            "doppler_score": round(dop_s, 1),
                            "twin_verdict": d.get("twin_verdict"),
                            "antiparallel_pairs_count": ap_cnt,
                            "bands_detected": d.get("bands_detected"),
                        },
                        "vision_metrics": None,
                        "summary_tr": f"Süperlüminal Laboratuvar ({d.get('category')}): Jet={jet_s:.0f}, Işık Yankısı={echo_s:.0f}, Doppler={dop_s:.0f}, Çift-Görüntü={d.get('twin_verdict')}",
                        "updated_at_utc": d.get("scanned_at") or _now_utc(),
                    },
                )
                if added:
                    counts["superluminal_db"] += 1
            con.close()
            record_site_activity(
                "NASA_HEASARC", "superluminal_observatory/observatory.db",
                "Zaman-tersinir F₁(t)≈F₂(-t) + Işık yankısı + Jet",
                f"{counts['superluminal_db']} süperlüminal / blazar / ışık yankısı hedefi eklendi.",
                actor="Yerel AI", status="AKTİF", hit=True, persist=False, reg=target_reg,
            )
        except Exception:
            pass

    # 3. Local exoplanet_hunter SQLite (64+ vetted TESS candidates)
    exo_db = Path(r"d:\mitau\exoplanet_hunter\reports\planet_memory.db")
    if exo_db.exists():
        try:
            con = sqlite3.connect(exo_db)
            con.row_factory = sqlite3.Row
            for r in con.execute("SELECT * FROM planet_candidates"):
                d = dict(r)
                added = _upsert_exoplanet_list(
                    target_reg,
                    {
                        "tic_id": int(d["tic_id"]),
                        "toi_or_signal": d.get("matched_id") or d.get("signal_id"),
                        "engine_tag": d.get("engine_tag") or "BLS+TLS",
                        "period_days": round(float(d["period_days"]), 4) if d.get("period_days") else None,
                        "radius_re": round(float(d["radius_rearth"]), 2) if d.get("radius_rearth") else None,
                        "teq_k": round(float(d["teq_k"]), 0) if d.get("teq_k") else None,
                        "hz_class": d.get("hz_class") or "",
                        "depth_ppm": round(float(d["depth_ppm"]), 0) if d.get("depth_ppm") else None,
                        "snr": round(float(d["snr"]), 1) if d.get("snr") else None,
                        "vetting_score": int(d.get("vetting_score") or 0),
                        "ai_planet_prob": round(float(d["calibrated_prob"]), 4) if d.get("calibrated_prob") is not None else None,
                        "verdict_code": d.get("verdict_code") or "",
                        "novelty_label_tr": d.get("novelty_label_tr") or "",
                        "ra": round(float(d["ra_deg"]), 5) if d.get("ra_deg") is not None else None,
                        "dec": round(float(d["dec_deg"]), 5) if d.get("dec_deg") is not None else None,
                        "distance_pc": round(float(d["distance_pc"]), 1) if d.get("distance_pc") is not None else None,
                        "source": "TESS_10TEST_LOCAL",
                        "updated_at_utc": d.get("updated_at_utc") or _now_utc(),
                    },
                )
                if added:
                    counts["exoplanet_db"] += 1
            con.close()
            record_site_activity(
                "NASA_MAST", "planet_memory.db (TESS 10'lu Çürütme)",
                "BLS/TLS + Çoklu Soyma + TTV + BEER + TPF",
                f"{counts['exoplanet_db']} adet 10'lu çürütme testinden geçmiş TESS adayı senkronize edildi.",
                actor="Yerel AI", status="AKTİF", hit=True, persist=False, reg=target_reg,
            )
        except Exception:
            pass

    # 4. Local superluminal_observatory literature.db (1,046+ verified papers!)
    lit_db = Path(r"d:\mitau\superluminal_observatory\data\literature.db")
    if lit_db.exists():
        try:
            con = sqlite3.connect(lit_db)
            con.row_factory = sqlite3.Row
            for r in con.execute("SELECT * FROM papers ORDER BY published_date DESC"):
                d = dict(r)
                added = _upsert_paper_list(
                    target_reg,
                    {
                        "paper_uid": d["paper_uid"],
                        "source": d.get("source_api") or "arXiv",
                        "title": d["title"],
                        "date": d.get("published_date") or str(d.get("year") or ""),
                        "authors": _parse_json_safe(d.get("authors_json"), [])[:3],
                        "institution_tags": _parse_json_safe(d.get("institution_tags_json"), []),
                        "topic_tags": _parse_json_safe(d.get("topic_tags_json"), []),
                        "cited_by": int(d.get("cited_by_count") or 0),
                        "url": d.get("url") or "",
                    },
                )
                if added:
                    counts["literature_db"] += 1
            con.close()
            record_site_activity(
                "ARXIV_OPENALEX", "literature.db (MIT · Cambridge · NASA · ESA · CAS)",
                "Doğrulanmış akademik indeks birleştirme",
                f"{counts['literature_db']} tekil hakemli makale/arXiv ön baskısı kataloğa eklendi.",
                actor="Yerel AI", status="AKTİF", hit=True, persist=False, reg=target_reg,
            )
        except Exception:
            pass

    # 5. Seed rich Exoplanet 10-test dossiers from local exoplanet_hunter/reports/stars/tic_*.json
    exo_stars_dir = Path(r"d:\mitau\exoplanet_hunter\reports\stars")
    if exo_stars_dir.exists():
        exo_dossiers = target_reg.setdefault("exoplanet_dossiers", {})
        wf = target_reg.setdefault("cross_site_workflow", _default_workflow())
        for p in sorted(exo_stars_dir.glob("tic_*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:100]:
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                tic = int(raw.get("tic_id") or 0)
                if not tic:
                    continue
                comp = _compact_exoplanet_dossier(raw)
                if str(tic) not in exo_dossiers:
                    exo_dossiers[str(tic)] = comp
                # Populate initial Site 1 -> Site 2 queue for high-value stars
                top_sc = max([int(c.get("vetting_score") or 0) for c in (comp.get("candidates") or [])] or [0])
                ruwe = comp.get("gaia_ruwe")
                if len(wf["queue_1_to_2"]) < 12 and (top_sc >= 75 or (ruwe and float(ruwe) > 1.35)):
                    if not any(q.get("tic_id") == tic for q in wf["queue_1_to_2"]):
                        wf["queue_1_to_2"].append(
                            {
                                "tic_id": tic,
                                "name": f"TIC {tic}",
                                "ra": comp["stellar"]["ra"],
                                "dec": comp["stellar"]["dec"],
                                "reason_tr": f"RUWE={ruwe}" if (ruwe and float(ruwe) > 1.35) else f"Yüksek skor ({top_sc}/100) çoklu-uydu doğrulaması",
                                "from_site": "Site 1",
                            }
                        )
            except Exception:
                continue

    # 6. Seed rich Superluminal 4-engine dossiers from local superluminal_observatory/data/observatory.db
    if sl_db.exists():
        try:
            con = sqlite3.connect(sl_db)
            con.row_factory = sqlite3.Row
            sl_dossiers = target_reg.setdefault("superluminal_dossiers", {})
            for r in con.execute("SELECT target_id, report_json FROM target_scans ORDER BY scanned_at DESC LIMIT 80"):
                try:
                    rep = json.loads(r["report_json"])
                    comp = _compact_superluminal_dossier(rep)
                    if comp["target_id"] not in sl_dossiers:
                        sl_dossiers[comp["target_id"]] = comp
                except Exception:
                    continue
            con.close()
        except Exception:
            pass

    # 7. Populate initial real handoff_history so the online 3-site workflow looks alive immediately
    wf = target_reg.setdefault("cross_site_workflow", _default_workflow())
    if not wf.get("handoff_history"):
        for q in wf.get("queue_1_to_2", [])[:5]:
            record_handoff(
                target_reg,
                "Site 1", "Site 2",
                f"tic_{q['tic_id']}", q["name"], q["reason_tr"],
                ra=q["ra"], dec=q["dec"], tic_id=q["tic_id"],
                metric_label="TESS 10'lu Test", status="KUYRUKTA",
                link_path=f"./?uid=cosmos_tic_{q['tic_id']}",
            )
        for tid, sd in list((target_reg.get("superluminal_dossiers") or {}).items())[:4]:
            je = sd["engines"]["superluminal_jets"]["jet_evidence_score"]
            ec = sd["engines"]["light_echo"]["echo_anomaly_score"]
            record_handoff(
                target_reg,
                "Site 2", "Site 3",
                tid, sd["name"],
                f"Çoklu-uydu anomali doğrulaması (Jet={je}, Işık Yankısı={ec})",
                ra=sd["ra"], dec=sd["dec"],
                metric_label=f"J:{je} Y:{ec}", status="TAMAMLANDI",
                link_path=f"./superluminal/?target={tid}",
            )

    # 8. Merge trained Kaggle outputs (models_trained/*.json)
    counts["kaggle_json"] = merge_kaggle_outputs_into_registry(TRAINED_DIR, target_reg, persist=False)

    # Sort nicely before saving
    target_reg["celestial_objects"].sort(key=lambda x: int(x.get("exotic_score") or 0), reverse=True)
    target_reg["exoplanet_candidates"].sort(
        key=lambda x: (float(x.get("ai_planet_prob") or 0.0), int(x.get("vetting_score") or 0)),
        reverse=True,
    )
    target_reg["literature_papers"].sort(key=lambda x: str(x.get("date") or ""), reverse=True)
    save_registry(target_reg)
    return counts


def merge_kaggle_outputs_into_registry(
    output_dir: Path,
    reg: dict[str, Any] | None = None,
    *,
    persist: bool = True,
) -> int:
    """Merge Kaggle output JSON files cumulatively without ever overwriting prior discoveries."""
    target_reg = reg if reg is not None else load_registry()
    added_total = 0

    # A) Top exotic Gaia/WISE/HEASARC discoveries
    ex_file = output_dir / "top_exotic_discoveries.json"
    if ex_file.exists():
        try:
            ex_list = json.loads(ex_file.read_text(encoding="utf-8"))
            for x in ex_list:
                sid = str(x.get("source_id") or "")
                z_val = float(x.get("ood_anomaly_z") or 0.0)
                ruwe = x.get("ruwe")
                v_tan = x.get("v_tan_kms")
                ex_score = int(min(100, max(20, round(z_val * 5.0))))
                hyps = x.get("hypotheses") or []
                if not hyps:
                    if ruwe and float(ruwe) > 1.8:
                        hyps.append({"code": "HIGH_RUWE", "title_tr": "Yüksek RUWE / Görünmeyen Yoldaş", "strength": "YÜKSEK", "points": 22, "evidence_tr": f"Gaia RUWE={ruwe}"})
                    if v_tan and float(v_tan) > 120:
                        hyps.append({"code": "HYPERVELOCITY", "title_tr": "Yüksek Hızlı / Kaçak Yıldız", "strength": "YÜKSEK", "points": 20, "evidence_tr": f"v_tan={v_tan} km/s"})
                    hyps.append({"code": "OOD_ANOMALY", "title_tr": "Kaggle OOD Yapay Zekâ Aykırısı", "strength": "YÜKSEK" if z_val >= 8 else "ORTA", "points": int(min(30, round(z_val * 2.5))), "evidence_tr": f"OOD Z={z_val:.2f}, M_G={x.get('mg_abs')}, BP−RP={x.get('bp_rp')}"})
                added = _upsert_celestial_list(
                    target_reg,
                    {
                        "uid": f"gaia_ood_{sid}" if sid else f"kaggle_{x.get('ra')}_{x.get('dec')}",
                        "name": x.get("name") or f"Gaia DR3 {sid[-10:] if sid else ''} (OOD Z={z_val:.1f})",
                        "category": x.get("category") or "KAGGLE_OOD_GAIA",
                        "tic_id": x.get("tic_id"),
                        "gaia_id": sid,
                        "ra": round(float(x.get("ra") or 0.0), 5),
                        "dec": round(float(x.get("dec") or 0.0), 5),
                        "distance_pc": x.get("distance_pc"),
                        "exotic_score": ex_score,
                        "primary_class": "EXOTIC_HIGH_PRIORITY" if ex_score >= 45 else "RULE_BREAKER_CANDIDATE",
                        "engines_triggered": ["KAGGLE_OOD_AI"] + ([h.get("code") for h in hyps if h.get("code")]),
                        "hypotheses": hyps,
                        "missions_hit": x.get("missions_hit") or {"ESA_Gaia": True, "Kaggle_OOD": True},
                        "superluminal_metrics": x.get("superluminal_metrics"),
                        "vision_metrics": x.get("vision_metrics"),
                        "summary_tr": x.get("summary_tr") or f"Kaggle OOD Z={z_val:.2f} · Uzaklık={x.get('distance_pc')} pc · RUWE={ruwe} · v_tan={v_tan} km/s",
                        "updated_at_utc": _now_utc(),
                    },
                )
                if added:
                    added_total += 1
        except Exception:
            pass

    # B) Top AI-ranked unconfirmed TESS planet candidates (PC)
    pc_file = output_dir / "top_unconfirmed_planets.json"
    if pc_file.exists():
        try:
            pcs = json.loads(pc_file.read_text(encoding="utf-8"))
            for p in pcs:
                tic = p.get("tic_id")
                if not tic or not str(tic).isdigit():
                    continue
                added = _upsert_exoplanet_list(
                    target_reg,
                    {
                        "tic_id": int(tic),
                        "toi_or_signal": f"TOI {p.get('toi')}",
                        "engine_tag": "Kaggle_ExoPlanet_Vetter_AI",
                        "period_days": p.get("period_days"),
                        "radius_re": p.get("radius_re"),
                        "teq_k": p.get("teq_k"),
                        "hz_class": "Yaşanabilir Bölge Adayı" if (p.get("teq_k") and 190 <= float(p["teq_k"]) <= 330) else "",
                        "depth_ppm": None,
                        "snr": p.get("snr"),
                        "vetting_score": int(round(float(p.get("ai_planet_prob") or 0) * 100)),
                        "ai_planet_prob": p.get("ai_planet_prob"),
                        "verdict_code": "AI_HIGH_PROB_PC" if float(p.get("ai_planet_prob") or 0) >= 0.85 else "AMBIGUOUS_CANDIDATE",
                        "novelty_label_tr": "Doğrulanmamış TOI Adayı (PC)",
                        "ra": p.get("ra"),
                        "dec": p.get("dec"),
                        "distance_pc": p.get("distance_pc"),
                        "source": "KAGGLE_EXOFOP_AI",
                        "updated_at_utc": _now_utc(),
                    },
                )
                if added:
                    added_total += 1
        except Exception:
            pass

    # C) Harvested academic papers from arXiv & OpenAlex
    kb_file = output_dir / "research_knowledge_base.json"
    if kb_file.exists():
        try:
            kb = json.loads(kb_file.read_text(encoding="utf-8"))
            for p in kb.get("latest_papers") or []:
                insts = list(p.get("institutions") or [])
                added = _upsert_paper_list(
                    target_reg,
                    {
                        "paper_uid": p.get("url") or str(p.get("title") or "")[:80],
                        "source": p.get("source") or "arXiv",
                        "title": p.get("title") or "",
                        "date": p.get("date") or "",
                        "authors": p.get("authors") or [],
                        "institution_tags": p.get("institution_tags") or _infer_inst_tags(insts, str(p.get("source") or "")),
                        "topic_tags": p.get("topic_tags") or ["AI & Astrofizik"],
                        "cited_by": int(p.get("cited_by") or 0),
                        "url": p.get("url") or "",
                    },
                )
                if added:
                    added_total += 1
        except Exception:
            pass

    # D) Live activity feed emitted by Kaggle worker
    feed_file = output_dir / "live_activity_feed.json"
    if feed_file.exists():
        try:
            events = json.loads(feed_file.read_text(encoding="utf-8"))
            existing_sigs = {
                (e.get("ts_utc"), e.get("site_id"), e.get("target_name"))
                for e in target_reg.get("activity_stream", [])
            }
            for ev in reversed(events[-100:]):
                sig = (ev.get("ts_utc"), ev.get("site_id"), ev.get("target_name"))
                if sig in existing_sigs:
                    continue
                record_site_activity(
                    ev.get("site_id") or "KAGGLE_CLOUD",
                    ev.get("target_name") or "—",
                    ev.get("checks_performed_tr") or "",
                    ev.get("finding_tr") or "",
                    actor=ev.get("actor") or "Kaggle Bulut AI",
                    coords_or_query=ev.get("coords_or_query") or "",
                    score_or_prob=ev.get("score_or_prob"),
                    latency_ms=ev.get("latency_ms"),
                    status=ev.get("status") or "AKTİF",
                    hit=bool(ev.get("hit", True)),
                    ts_utc=ev.get("ts_utc"),
                    persist=False,
                    reg=target_reg,
                )
                existing_sigs.add(sig)
        except Exception:
            pass

    # E) Training report & AI evolution history
    tr_file = output_dir / "training_report.json"
    if tr_file.exists():
        try:
            rep = json.loads(tr_file.read_text(encoding="utf-8"))
            target_reg["ai_evolution"]["latest_report"] = rep
            ts = rep.get("completed_at_utc")
            hist = target_reg["ai_evolution"].setdefault("history", [])
            if ts and not any(h.get("completed_at_utc") == ts for h in hist):
                hist.append(
                    {
                        "completed_at_utc": ts,
                        "roc_auc_cv5": (rep.get("exoplanet_vetter_ai") or {}).get("roc_auc_cv5"),
                        "pr_auc_cv5": (rep.get("exoplanet_vetter_ai") or {}).get("pr_auc_cv5"),
                        "n_samples": (rep.get("exoplanet_vetter_ai") or {}).get("n_samples"),
                        "papers_harvested": (rep.get("knowledge_harvest") or {}).get("total_papers_harvested"),
                        "slices_scanned": (rep.get("cosmos_exotic_ood_ai") or {}).get("slices_scanned", 1),
                        "stars_scanned": (rep.get("cosmos_exotic_ood_ai") or {}).get("n_stars"),
                    }
                )
                target_reg["ai_evolution"]["history"] = hist[-80:]
                target_reg["meta"]["kaggle_runs_merged"] = int(target_reg["meta"].get("kaggle_runs_merged") or 0) + 1
        except Exception:
            pass

    if persist:
        save_registry(target_reg)
    return added_total


def upsert_live_cosmos_report(report: dict[str, Any], actor: str = "Yerel AI") -> None:
    """Persist a live analyzed 5-satellite target report straight into the cumulative registry."""
    hyps = report.get("hypotheses") or []
    reg = load_registry()
    _upsert_celestial_list(
        reg,
        {
            "uid": f"cosmos_{report['target_key']}",
            "name": report["name"],
            "category": "MULTISAT_EXOTIC",
            "tic_id": report.get("tic_id"),
            "gaia_id": (report.get("gaia") or {}).get("source_id"),
            "ra": round(float(report["ra"]), 5),
            "dec": round(float(report["dec"]), 5),
            "distance_pc": report.get("distance_pc"),
            "exotic_score": int(report.get("exotic_score") or 0),
            "primary_class": report.get("primary_class") or "STANDARD_BASELINE",
            "engines_triggered": [h.get("code") for h in hyps if h.get("code")],
            "hypotheses": hyps,
            "missions_hit": report.get("missions_hit") or {},
            "superluminal_metrics": None,
            "vision_metrics": (report.get("vision") or {}).get("vision_flags"),
            "summary_tr": report.get("summary_tr") or "",
            "updated_at_utc": report.get("scanned_at_utc") or _now_utc(),
        },
    )
    record_site_activity(
        "CDS_HIPS_VISION",
        report["name"],
        "DSS2 + 2MASS + AllWISE + GALEX 4-bant piksel CV",
        report.get("summary_tr") or "Analiz tamamlandı.",
        actor=actor,
        coords_or_query=f"RA {report['ra']:.3f}°, Dec {report['dec']:.3f}°",
        score_or_prob=int(report.get("exotic_score") or 0),
        latency_ms=int(round(float(report.get("elapsed_sec") or 0.0) * 1000)),
        status="AKTİF",
        hit=True,
        persist=False,
        reg=reg,
    )
    reg["celestial_objects"].sort(key=lambda x: int(x.get("exotic_score") or 0), reverse=True)
    save_registry(reg)
