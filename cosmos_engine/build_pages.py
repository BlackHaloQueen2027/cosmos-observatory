"""Build static GitHub Pages catalog (docs/catalog.json) from local SQLite + Kaggle Self-Evolving AI outputs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .memory import PROJECT_ROOT, list_targets

DOCS_DIR = PROJECT_ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)
TRAINED_DIR = PROJECT_ROOT / "models_trained"


def _read_json(path: Path, default):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return default


def build_static_catalog() -> Path:
    targets = list_targets()
    training_report = _read_json(TRAINED_DIR / "training_report.json", {})
    kaggle_exotics = _read_json(TRAINED_DIR / "top_exotic_discoveries.json", [])
    top_unconfirmed = _read_json(TRAINED_DIR / "top_unconfirmed_planets.json", [])
    research_kb = _read_json(TRAINED_DIR / "research_knowledge_base.json", {})
    evo_hist = _read_json(TRAINED_DIR / "evolution_history.json", [])

    payload = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "n_observatory_targets": len(targets),
        "n_kaggle_ood_exotics": len(kaggle_exotics),
        "n_unconfirmed_ranked": len(top_unconfirmed),
        "training_report": training_report,
        "evolution_history": evo_hist,
        "research_kb": research_kb,
        "targets": targets,
        "top_unconfirmed_planets": top_unconfirmed,
        "kaggle_ood_exotics": kaggle_exotics,
    }
    out = DOCS_DIR / "catalog.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    p = build_static_catalog()
    print(f"Built static GitHub Pages catalog: {p}")
