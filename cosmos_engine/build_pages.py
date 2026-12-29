"""Build static GitHub Pages catalog (docs/catalog.json) from local SQLite + Kaggle AI outputs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .memory import PROJECT_ROOT, list_targets

DOCS_DIR = PROJECT_ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)
TRAINED_DIR = PROJECT_ROOT / "models_trained"


def build_static_catalog() -> Path:
    targets = list_targets()
    training_report = {}
    tr_path = TRAINED_DIR / "training_report.json"
    if tr_path.exists():
        try:
            training_report = json.loads(tr_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    kaggle_exotics = []
    ke_path = TRAINED_DIR / "top_exotic_discoveries.json"
    if ke_path.exists():
        try:
            kaggle_exotics = json.loads(ke_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    payload = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "n_observatory_targets": len(targets),
        "n_kaggle_ood_exotics": len(kaggle_exotics),
        "training_report": training_report,
        "targets": targets,
        "kaggle_ood_exotics": kaggle_exotics,
    }
    out = DOCS_DIR / "catalog.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    p = build_static_catalog()
    print(f"Built static GitHub Pages catalog: {p}")
