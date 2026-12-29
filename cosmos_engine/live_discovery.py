"""Autonomous Live Sky Discovery: queries ESA Gaia & NASA IRSA AllWISE TAP to find NEW exotic rule-breakers."""

from __future__ import annotations

import random
from typing import Any

import httpx

from .missions import GAIA_TAP_URL, HEADERS, IRSA_TAP_URL


def discover_gaia_exotic_candidates(limit: int = 8) -> list[dict[str, Any]]:
    """Query ESA Gaia DR3 live for extreme RUWE (silent BH/compact companions) & high-velocity runaway stars."""
    # Randomize RA slice so every discovery cycle explores a fresh region of the sky!
    ra0 = random.uniform(10.0, 340.0)
    ra1 = ra0 + 12.0
    found: list[dict[str, Any]] = []

    queries = [
        (
            "Gaia Yüksek-RUWE Yoldaş Adayı",
            f"SELECT TOP {max(2, limit//2)} source_id, ra, dec, ruwe, phot_g_mean_mag, parallax "
            f"FROM gaiadr3.gaia_source "
            f"WHERE ra BETWEEN {ra0:.2f} AND {ra1:.2f} AND phot_g_mean_mag BETWEEN 9.0 AND 13.5 "
            f"AND ruwe > 4.5 AND parallax > 1.5 ORDER BY ruwe DESC",
        ),
        (
            "Gaia Hızlı / Kaçak Yıldız Adayı",
            f"SELECT TOP {max(2, limit//2)} source_id, ra, dec, pmra, pmdec, phot_g_mean_mag, parallax "
            f"FROM gaiadr3.gaia_source "
            f"WHERE ra BETWEEN {ra0:.2f} AND {ra1:.2f} AND phot_g_mean_mag BETWEEN 10.0 AND 14.5 "
            f"AND parallax BETWEEN 0.4 AND 3.0 AND (pmra*pmra + pmdec*pmdec) > 4000 "
            f"ORDER BY phot_g_mean_mag ASC",
        ),
    ]

    for tag, adql in queries:
        try:
            with httpx.Client(timeout=20.0, headers=HEADERS) as client:
                r = client.get(
                    GAIA_TAP_URL,
                    params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
                )
                if r.status_code != 200:
                    continue
                payload = r.json()
            cols = [m["name"] for m in payload.get("metadata", [])]
            for row_vals in payload.get("data", []):
                row = dict(zip(cols, row_vals))
                sid = str(row["source_id"])
                found.append(
                    {
                        "target_key": f"gaia_{sid[-10:]}",
                        "name": f"Gaia {sid[-8:]} ({tag})",
                        "tic_id": None,
                        "ra": float(row["ra"]),
                        "dec": float(row["dec"]),
                    }
                )
        except Exception:
            continue
    return found[:limit]


def discover_wise_ir_exotic_candidates(limit: int = 6) -> list[dict[str, Any]]:
    """Query NASA IRSA AllWISE live for extreme mid-IR excess (W1-W2 > 0.8: dusty collisions / obscured AGNs)."""
    ra0 = random.uniform(15.0, 335.0)
    ra1 = ra0 + 8.0
    adql = (
        f"SELECT TOP {limit} designation, ra, dec, w1mpro, w2mpro, w3mpro "
        f"FROM allwise_p3as_psd "
        f"WHERE ra BETWEEN {ra0:.2f} AND {ra1:.2f} AND dec BETWEEN -40 AND 40 "
        f"AND w1mpro < 13.5 AND (w1mpro - w2mpro) > 0.85 AND (w1mpro - w3mpro) > 2.5"
    )
    found: list[dict[str, Any]] = []
    try:
        with httpx.Client(timeout=20.0, headers=HEADERS) as client:
            r = client.get(IRSA_TAP_URL, params={"QUERY": adql, "FORMAT": "json"})
            if r.status_code != 200:
                return []
            payload = r.json()
        cols = [m["name"] for m in payload.get("metadata", [])]
        for row_vals in payload.get("data", []):
            row = dict(zip(cols, row_vals))
            des = str(row["designation"])
            found.append(
                {
                    "target_key": f"wise_{des[:12]}",
                    "name": f"WISE {des[:10]} (Aşırı Kızılötesi / Toz Adayı)",
                    "tic_id": None,
                    "ra": float(row["ra"]),
                    "dec": float(row["dec"]),
                }
            )
    except Exception:
        pass
    return found[:limit]


def discover_live_exotic_batch(limit: int = 10) -> list[dict[str, Any]]:
    """Combine live ESA Gaia + NASA AllWISE rule-breaker discoveries."""
    out = discover_gaia_exotic_candidates(limit=max(4, limit // 2))
    out.extend(discover_wise_ir_exotic_candidates(limit=max(4, limit // 2)))
    return out[:limit]
