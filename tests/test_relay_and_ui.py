"""Automated tests for cumulative registry, Gaia 503 mirror fallback, cloud relay, and unified FastAPI UI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from cosmos_engine.build_pages import build_static_catalog
from cosmos_engine.cloud_relay import run_relay
from cosmos_engine.registry import load_registry, seed_from_local_observatories
from cosmos_engine.webapp import app

TRAINER_DIR = Path(__file__).resolve().parent.parent / "kaggle_trainer"
if str(TRAINER_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINER_DIR))
import train_evolving_ai as marathon  # noqa: E402


def test_seed_merges_all_local_observatories_without_25_cap():
    reg = load_registry()
    seed_from_local_observatories(reg)
    assert len(reg["celestial_objects"]) >= 50
    assert len(reg["exoplanet_candidates"]) >= 60
    assert len(reg["literature_papers"]) >= 1000
    assert len(reg["site_telemetry"]) == 8
    assert len(reg["activity_stream"]) >= 3


def test_gaia_resilient_falls_back_to_mast_on_esa_503():
    calls = []

    def fake_fetch(url: str, *, data=None, timeout=45, retries=4):
        calls.append(url)
        if "gea.esac.esa.int" in url:
            raise RuntimeError("HTTP Error 503: Service Unavailable")
        if "mast.stsci.edu" in url:
            return json.dumps({
                "data": [{
                    "source_id": "1234567890123",
                    "ra": 85.1, "dec": -35.2, "parallax": 10.0,
                    "pmra": 25.0, "pmdec": -10.0, "phot_g_mean_mag": 11.2,
                    "bp_rp": 1.1, "ruwe": 3.4, "astrometric_excess_noise": 0.9,
                }]
            })
        return "{}"

    with patch.object(marathon, "_fetch_with_retry", side_effect=fake_fetch):
        rows, src = marathon.query_gaia_resilient(80.0, 90.0, limit=100)
    assert len(rows) >= 1
    assert "MAST" in src
    assert any("gea.esac.esa.int" in u for u in calls)
    assert any("mast.stsci.edu" in u for u in calls)


def test_cloud_relay_builds_valid_catalog():
    res = run_relay(accelerator="cpu", skip_kaggle=True, skip_live_scan=True, actor="Pytest Relay")
    out_path = Path(res["catalog_path"])
    assert out_path.exists()
    assert out_path.stat().st_size < 4 * 1024 * 1024  # stays lightweight for GitHub Pages
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["counts"]["celestial_total"] >= 50
    assert data["counts"]["exoplanets_total"] >= 60
    assert data["counts"]["papers_total"] >= 1000
    assert "site_telemetry" in data and len(data["site_telemetry"]) == 8


def test_webapp_live_activity_and_ui_endpoints():
    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Canlı Ajan Sahnesi" in r_home.text
    r_health = client.get("/health")
    assert r_health.status_code == 200
    r_live = client.get("/api/live-activity")
    assert r_live.status_code == 200
    payload = r_live.json()
    assert payload["counts"]["papers_total"] >= 1000
    assert len(payload["site_telemetry"]) == 8

    r_ag = client.get("/api/agent-live", headers={"Origin": "http://127.0.0.1:8765"})
    assert r_ag.status_code == 200
    assert r_ag.headers.get("access-control-allow-origin") == "*"
    ag = r_ag.json()
    assert ag["app_id"] == "cosmos_anomaly_engine"
    assert ag["port"] == 8770
    assert "recent_events" in ag and "current_target" in ag and "current_step" in ag


def test_three_independent_online_sites_have_zero_localhost_links():
    docs = Path(__file__).resolve().parent.parent / "docs"
    for rel in ("index.html", "exoplanet/index.html", "superluminal/index.html"):
        p = docs / rel
        assert p.exists(), f"Missing online site: {p}"
        html = p.read_text(encoding="utf-8")
        assert "127.0.0.1" not in html, f"Found localhost link in {rel}"
        assert "localhost" not in html, f"Found localhost reference in {rel}"

    for jname in ("live_state.json", "catalog.json", "exoplanet_data.json", "superluminal_data.json"):
        jp = docs / jname
        assert jp.exists(), f"Missing JSON pack: {jp}"
        data = json.loads(jp.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        assert jp.stat().st_size < 5 * 1024 * 1024

    hub_html = (docs / "index.html").read_text(encoding="utf-8")
    for token in ("Canlı Ajan Sahnesi", "10 Maddelik Çürütme", "Zaman-Tersinir", "exoplanet_data.json", "superluminal_data.json"):
        assert token in hub_html, f"Missing unified single-site token: {token}"


def test_daily_email_digest_builds_verified_html_without_localhost():
    from cosmos_engine.daily_email_digest import build_daily_digest

    digest = build_daily_digest(fetch_images=False)
    assert digest["total_high_confidence"] >= 1
    assert "Neden Kesin / Yüksek Güvenilirlikli?" in digest["html_body"]
    assert "127.0.0.1" not in digest["html_body"]
    assert "https://blackhaloqueen2027.github.io/cosmos-observatory/" in digest["html_body"]


def test_unified_archive_tab_and_live_reload_present():
    hub_html = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")
    for token in ("Geçmiş İnceleme Arşivi", "view-archive", "RAW_EXO", "RAW_CAT", "RAW_SL", "kExoCand", "kInsp"):
        assert token in hub_html, f"Missing live-reload/archive token: {token}"
    assert "127.0.0.1" not in hub_html
    assert "localhost" not in hub_html



