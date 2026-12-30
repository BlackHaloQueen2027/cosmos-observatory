"""Multi-Satellite Space Archive Connectors (ESA Gaia + NASA IRSA AllWISE/NEOWISE + NASA HEASARC X/Gamma + NASA MAST + CDS Multi-Band Sky)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from astropy.io import fits

from .memory import CACHE_DIR
from .registry import record_site_activity

GAIA_TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
IRSA_TAP_URL = "https://irsa.ipac.caltech.edu/TAP/sync"
HEASARC_TAP_URL = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync"
MAST_INVOKE_URL = "https://mast.stsci.edu/api/v0/invoke"
MAST_DOWNLOAD_URL = "https://mast.stsci.edu/api/v0.1/Download/file"
CDS_HIPS_URL = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"

HEADERS = {"User-Agent": "Cosmos-MultiSatellite-Anomaly-Engine/1.0"}

MISSION_CACHE = CACHE_DIR / "missions"
FITS_CACHE = CACHE_DIR / "fits"
SKY_CACHE = CACHE_DIR / "sky_bands"
for _d in (MISSION_CACHE, FITS_CACHE, SKY_CACHE):
    _d.mkdir(parents=True, exist_ok=True)


def _safe_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _cache_read(path: Path, max_age_days: float = 14.0) -> Any | None:
    if path.exists() and (time.time() - path.stat().st_mtime) < max_age_days * 86400:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _cache_write(path: Path, obj: Any) -> None:
    try:
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def query_esa_gaia(ra: float, dec: float, radius_deg: float = 0.008) -> dict[str, Any]:
    """Query ESA Gaia DR3/DR4 TAP for astrometry, RUWE, HR diagram (MG vs BP-RP), and 3D space velocity."""
    key = f"gaia_{ra:.4f}_{dec:.4f}.json"
    cpath = MISSION_CACHE / key
    cached = _cache_read(cpath)
    if cached is not None:
        return cached

    adql = (
        "SELECT TOP 3 source_id, ra, dec, parallax, parallax_error, pmra, pmdec, "
        "phot_g_mean_mag, bp_rp, ruwe, astrometric_excess_noise, "
        "radial_velocity, phot_variable_flag, non_single_star "
        "FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_deg:.4f})) "
        "ORDER BY phot_g_mean_mag ASC"
    )
    try:
        t0 = time.time()
        with httpx.Client(timeout=18.0, headers=HEADERS) as client:
            r = client.get(
                GAIA_TAP_URL,
                params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
            )
            r.raise_for_status()
            payload = r.json()
        ms = (time.time() - t0) * 1000.0
        meta_names = [m["name"] for m in payload.get("metadata", [])]
        rows = payload.get("data", [])
        if not rows:
            res = {"available": True, "found": False}
            _cache_write(cpath, res)
            record_site_activity("ESA_GAIA", f"RA {ra:.3f}°, Dec {dec:.3f}°", "RUWE · Hız · HR Diyagramı", "Bu konide Gaia kaynağı yok.", latency_ms=ms, hit=False)
            return res
        row = dict(zip(meta_names, rows[0]))
        plx = _safe_float(row.get("parallax"))
        pmra = _safe_float(row.get("pmra")) or 0.0
        pmdec = _safe_float(row.get("pmdec")) or 0.0
        gmag = _safe_float(row.get("phot_g_mean_mag"))
        bprp = _safe_float(row.get("bp_rp"))
        ruwe = _safe_float(row.get("ruwe"))
        aen = _safe_float(row.get("astrometric_excess_noise")) or 0.0
        rv = _safe_float(row.get("radial_velocity"))

        dist_pc = (1000.0 / plx) if (plx is not None and plx > 0.05) else None
        mg_abs = (gmag - 5.0 * math.log10(dist_pc) + 5.0) if (gmag is not None and dist_pc is not None) else None
        pm_tot = math.hypot(pmra, pmdec)
        # Tangential velocity: v_tan (km/s) = 4.74047 * (pm_arcsec/yr) * dist_pc
        v_tan_kms = (4.74047 * (pm_tot / 1000.0) * dist_pc) if dist_pc is not None else None
        v_3d_kms = math.hypot(v_tan_kms, rv) if (v_tan_kms is not None and rv is not None) else v_tan_kms

        res = {
            "available": True,
            "found": True,
            "source_id": str(row.get("source_id")),
            "ra": _safe_float(row.get("ra")),
            "dec": _safe_float(row.get("dec")),
            "parallax_mas": plx,
            "distance_pc": round(dist_pc, 2) if dist_pc else None,
            "distance_ly": round(dist_pc * 3.26156, 1) if dist_pc else None,
            "g_mag": round(gmag, 3) if gmag is not None else None,
            "bp_rp": round(bprp, 3) if bprp is not None else None,
            "mg_abs": round(mg_abs, 3) if mg_abs is not None else None,
            "ruwe": round(ruwe, 3) if ruwe is not None else None,
            "astrometric_excess_noise": round(aen, 3),
            "v_tan_kms": round(v_tan_kms, 1) if v_tan_kms is not None else None,
            "v_3d_kms": round(v_3d_kms, 1) if v_3d_kms is not None else None,
            "radial_velocity_kms": round(rv, 2) if rv is not None else None,
            "phot_variable_flag": str(row.get("phot_variable_flag") or ""),
            "non_single_star": int(row.get("non_single_star") or 0),
            "n_neighbors_cone": len(rows),
        }
        _cache_write(cpath, res)
        record_site_activity(
            "ESA_GAIA",
            f"Gaia {res['source_id'][-8:]}",
            "RUWE · Hız · HR Diyagramı · Yalpalama",
            f"RUWE={res['ruwe']}, v_tan={res['v_tan_kms']} km/s, d={res['distance_pc']} pc",
            coords_or_query=f"RA {ra:.3f}°, Dec {dec:.3f}°",
            score_or_prob=res["ruwe"],
            latency_ms=ms,
            status="AKTİF",
            hit=True,
        )
        return res
    except Exception as exc:
        # Automatic fallback to NASA MAST Gaia DR3 mirror on ESA HTTP 503 / timeout!
        try:
            t1 = time.time()
            req_payload = {
                "service": "Mast.Catalogs.GaiaDR3.Cone",
                "params": {"ra": float(ra), "dec": float(dec), "radius": float(radius_deg)},
                "format": "json",
                "pagesize": 3,
                "page": 1,
            }
            with httpx.Client(timeout=18.0, headers=HEADERS) as client:
                r2 = client.post(MAST_INVOKE_URL, data={"request": json.dumps(req_payload)})
                r2.raise_for_status()
                rows2 = r2.json().get("data") or []
            ms2 = (time.time() - t1) * 1000.0
            if rows2:
                row = rows2[0]
                plx = _safe_float(row.get("parallax"))
                pmra = _safe_float(row.get("pmra")) or 0.0
                pmdec = _safe_float(row.get("pmdec")) or 0.0
                gmag = _safe_float(row.get("phot_g_mean_mag"))
                dist_pc = (1000.0 / plx) if (plx is not None and plx > 0.05) else None
                mg_abs = (gmag - 5.0 * math.log10(dist_pc) + 5.0) if (gmag is not None and dist_pc is not None) else None
                v_tan_kms = (4.74047 * (math.hypot(pmra, pmdec) / 1000.0) * dist_pc) if dist_pc is not None else None
                res = {
                    "available": True, "found": True, "source_id": str(row.get("source_id") or ""),
                    "ra": _safe_float(row.get("ra")), "dec": _safe_float(row.get("dec")),
                    "parallax_mas": plx, "distance_pc": round(dist_pc, 2) if dist_pc else None,
                    "distance_ly": round(dist_pc * 3.26156, 1) if dist_pc else None,
                    "g_mag": round(gmag, 3) if gmag is not None else None,
                    "bp_rp": _safe_float(row.get("bp_rp")),
                    "mg_abs": round(mg_abs, 3) if mg_abs is not None else None,
                    "ruwe": _safe_float(row.get("ruwe")),
                    "astrometric_excess_noise": _safe_float(row.get("astrometric_excess_noise")) or 0.0,
                    "v_tan_kms": round(v_tan_kms, 1) if v_tan_kms is not None else None,
                    "v_3d_kms": round(v_tan_kms, 1) if v_tan_kms is not None else None,
                    "radial_velocity_kms": _safe_float(row.get("radial_velocity")),
                    "phot_variable_flag": str(row.get("phot_variable_flag") or ""),
                    "non_single_star": 0, "n_neighbors_cone": len(rows2),
                    "mirror": "NASA MAST Gaia DR3",
                }
                _cache_write(cpath, res)
                record_site_activity(
                    "NASA_MAST", f"Gaia Aynası {res['source_id'][-8:]}",
                    "ESA Yedeği → MAST GaiaDR3 Cone",
                    f"RUWE={res['ruwe']}, d={res['distance_pc']} pc",
                    coords_or_query=f"RA {ra:.3f}°, Dec {dec:.3f}°",
                    latency_ms=ms2, status="YEDEK_AYNA", hit=True,
                )
                return res
        except Exception:
            pass
        return {"available": False, "found": False, "error": str(exc)[:140]}


def query_nasa_irsa_wise(ra: float, dec: float, radius_deg: float = 0.008) -> dict[str, Any]:
    """Query NASA IRSA TAP (AllWISE / NEOWISE) for mid-infrared dust excess (W1-W2, W1-W3) & IR variability."""
    key = f"irsa_wise_{ra:.4f}_{dec:.4f}.json"
    cpath = MISSION_CACHE / key
    cached = _cache_read(cpath)
    if cached is not None:
        return cached

    adql = (
        "SELECT TOP 2 designation, ra, dec, w1mpro, w2mpro, w3mpro, w4mpro, var_flg "
        "FROM allwise_p3as_psd "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_deg:.4f}))=1"
    )
    try:
        t0 = time.time()
        with httpx.Client(timeout=18.0, headers=HEADERS) as client:
            r = client.get(IRSA_TAP_URL, params={"QUERY": adql, "FORMAT": "json"})
            r.raise_for_status()
            payload = r.json()
        ms = (time.time() - t0) * 1000.0
        meta_names = [m["name"] for m in payload.get("metadata", [])]
        rows = payload.get("data", [])
        if not rows:
            res = {"available": True, "found": False}
            _cache_write(cpath, res)
            return res
        row = dict(zip(meta_names, rows[0]))
        w1 = _safe_float(row.get("w1mpro"))
        w2 = _safe_float(row.get("w2mpro"))
        w3 = _safe_float(row.get("w3mpro"))
        w4 = _safe_float(row.get("w4mpro"))
        w1_w2 = round(w1 - w2, 3) if (w1 is not None and w2 is not None) else None
        w1_w3 = round(w1 - w3, 3) if (w1 is not None and w3 is not None) else None
        var_flg = str(row.get("var_flg") or "")
        # WISE var_flg: 4 digits (W1..W4), >=6 indicates probable IR variability
        ir_var_digits = [int(ch) for ch in var_flg[:2] if ch.isdigit()]
        ir_variable = any(d >= 6 for d in ir_var_digits)
        res = {
            "available": True,
            "found": True,
            "designation": str(row.get("designation") or ""),
            "w1": w1,
            "w2": w2,
            "w3": w3,
            "w4": w4,
            "w1_minus_w2": w1_w2,
            "w1_minus_w3": w1_w3,
            "var_flg": var_flg,
            "ir_variable": ir_variable,
        }
        _cache_write(cpath, res)
        record_site_activity(
            "NASA_IRSA",
            f"AllWISE {res['designation'][:12]}",
            "Orta-IR Toz/Enkaz (W1−W2, W1−W3) & Değişkenlik",
            f"W1−W2={w1_w2}, W1−W3={w1_w3}, var_flg={var_flg}",
            coords_or_query=f"RA {ra:.3f}°, Dec {dec:.3f}°",
            score_or_prob=w1_w2,
            latency_ms=ms,
            status="AKTİF",
            hit=True,
        )
        return res
    except Exception as exc:
        return {"available": False, "found": False, "error": str(exc)[:140]}


def query_nasa_heasarc_high_energy(ra: float, dec: float, radius_deg: float = 0.03) -> dict[str, Any]:
    """Query NASA HEASARC TAP (XMM-Newton / Chandra X-ray + Fermi Gamma-Ray) for compact-object counterparts."""
    key = f"heasarc_{ra:.4f}_{dec:.4f}.json"
    cpath = MISSION_CACHE / key
    cached = _cache_read(cpath)
    if cached is not None:
        return cached

    hits: list[dict[str, Any]] = []
    # Query XMM-Newton X-ray Master and Fermi-LAT 4FGL Gamma-Ray catalogs
    catalogs = [
        ("XMM-Newton (X-Işını)", "xmmmaster", 0.03),
        ("Swift XRT (X-Işını)", "swiftmastr", 0.03),
        ("Fermi-LAT (Gama-Işını)", "fermilpsc", 0.08),
    ]
    any_ok = False
    t0_h = time.time()
    for label, tbl, rad in catalogs:
        adql = (
            f"SELECT TOP 2 name, ra, dec FROM {tbl} "
            f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {rad:.4f}))=1"
        )
        try:
            with httpx.Client(timeout=12.0, headers=HEADERS) as client:
                r = client.get(
                    HEASARC_TAP_URL,
                    params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
                )
                if r.status_code == 200:
                    any_ok = True
                    payload = r.json()
                    rows = payload.get("data", [])
                    if rows:
                        hits.append({"mission": label, "catalog": tbl, "n_obs": len(rows), "sample": str(rows[0][0])})
        except Exception:
            continue

    ms_h = (time.time() - t0_h) * 1000.0
    res = {
        "available": any_ok,
        "found": len(hits) > 0,
        "n_high_energy_matches": len(hits),
        "matches": hits,
    }
    if any_ok:
        _cache_write(cpath, res)
        record_site_activity(
            "NASA_HEASARC",
            f"RA {ra:.3f}°, Dec {dec:.3f}°",
            "XMM-Newton · Swift XRT · Fermi-LAT (X/Gama)",
            f"{len(hits)} yüksek enerjili eşleşme" if hits else "Bu konide X/Gama kaynağı yok.",
            coords_or_query=f"RA {ra:.3f}°, Dec {dec:.3f}°",
            latency_ms=ms_h,
            status="AKTİF",
            hit=len(hits) > 0,
        )
    return res


def query_nasa_mast_missions(tic_id: int | None, ra: float, dec: float) -> dict[str, Any]:
    """Query NASA MAST CAOM for TESS lightcurve URLs and multi-mission coverage (JWST, HST, Kepler, GALEX)."""
    if not tic_id:
        return {"available": True, "tess_sectors": [], "latest_lc_url": None, "other_missions": []}

    key = f"mast_tic_{int(tic_id)}.json"
    cpath = MISSION_CACHE / key
    cached = _cache_read(cpath, max_age_days=7.0)
    if cached is not None:
        return cached

    payload = {
        "service": "Mast.Caom.Filtered",
        "format": "json",
        "params": {
            "columns": "obs_collection,provenance_name,sequence_number,t_exptime,dataproduct_type,dataURL",
            "filters": [{"paramName": "target_name", "values": [str(int(tic_id))]}],
        },
    }
    try:
        t0_m = time.time()
        with httpx.Client(timeout=18.0, headers=HEADERS) as client:
            r = client.post(MAST_INVOKE_URL, data={"request": json.dumps(payload)})
            r.raise_for_status()
            rows = r.json().get("data") or []
        ms_m = (time.time() - t0_m) * 1000.0

        lc_rows = [
            x for x in rows
            if x.get("obs_collection") == "TESS"
            and str(x.get("dataURL") or "").endswith("s_lc.fits")
            and str(x.get("provenance_name") or "").upper() == "SPOC"
        ]
        if not lc_rows:
            lc_rows = [
                x for x in rows
                if x.get("obs_collection") == "TESS"
                and (str(x.get("dataURL") or "").endswith("_lc.fits") or str(x.get("dataURL") or "").endswith("_llc.fits"))
            ]
        lc_rows.sort(key=lambda x: int(x.get("sequence_number") or 0), reverse=True)
        sectors = sorted({int(x["sequence_number"]) for x in lc_rows if x.get("sequence_number") is not None})
        other_missions = sorted({str(x.get("obs_collection")) for x in rows if x.get("obs_collection") and x.get("obs_collection") != "TESS"})

        res = {
            "available": True,
            "tess_sectors": sectors,
            "n_tess_sectors": len(sectors),
            "latest_lc_url": lc_rows[0]["dataURL"] if lc_rows else None,
            "other_missions": other_missions,
        }
        _cache_write(cpath, res)
        record_site_activity(
            "NASA_MAST",
            f"TIC {tic_id}",
            "TESS · HST · JWST · GALEX Arşiv Kapsamı",
            f"{len(sectors)} TESS sektörü · Ek: {', '.join(other_missions[:4]) or 'yok'}",
            coords_or_query=f"RA {ra:.3f}°, Dec {dec:.3f}°",
            latency_ms=ms_m,
            status="AKTİF",
            hit=bool(sectors or other_missions),
        )
        return res
    except Exception as exc:
        return {"available": False, "tess_sectors": [], "latest_lc_url": None, "other_missions": [], "error": str(exc)[:140]}


def load_tess_lightcurve_for_anomaly(data_url: str | None) -> dict[str, Any]:
    """Download/cache 1 TESS SPOC FITS light curve and return clean normalized arrays + quality mask."""
    if not data_url:
        return {"available": False}
    fname = data_url.split("/")[-1]
    fpath = FITS_CACHE / fname
    if not (fpath.exists() and fpath.stat().st_size > 8000):
        # Also check if exoplanet_hunter already cached this exact FITS file to save bandwidth!
        shared_path = Path(r"d:\mitau\exoplanet_hunter\data_cache\fits") / fname
        if shared_path.exists() and shared_path.stat().st_size > 8000:
            fpath = shared_path
        else:
            tmp = fpath.with_suffix(".part")
            try:
                with httpx.Client(timeout=45.0, follow_redirects=True, headers=HEADERS) as client:
                    with client.stream("GET", MAST_DOWNLOAD_URL, params={"uri": data_url}) as resp:
                        resp.raise_for_status()
                        with tmp.open("wb") as fh:
                            for ch in resp.iter_bytes(65536):
                                fh.write(ch)
                tmp.replace(fpath)
            except Exception as exc:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except Exception:
                        pass
                return {"available": False, "error": str(exc)[:140]}

    try:
        with fits.open(fpath, memmap=False) as hdul:
            tbl = hdul[1].data
            h0 = hdul[0].header
            h1 = hdul[1].header
            names = {n.upper() for n in tbl.names}
            t = np.asarray(tbl["TIME"], dtype=np.float64)
            q = np.asarray(tbl["QUALITY"], dtype=np.int64) if "QUALITY" in names else np.zeros(len(t), dtype=np.int64)
            fcol = "PDCSAP_FLUX" if "PDCSAP_FLUX" in names else ("KSPSAP_FLUX" if "KSPSAP_FLUX" in names else "SAP_FLUX")
            f = np.asarray(tbl[fcol], dtype=np.float64)
            good = np.isfinite(t) & np.isfinite(f) & (f > 0) & ((q & 0b0001101110111111) == 0)
            if np.sum(good) < 150:
                good = np.isfinite(t) & np.isfinite(f) & (f > 0)
            t = t[good]
            f = f[good]
            f = f / float(np.nanmedian(f))
            order = np.argsort(t)
            t, f = t[order], f[order]
            return {
                "available": True,
                "sector": int(h1.get("SECTOR", 0) or 0),
                "crowdsap": float(_safe_float(h1.get("CROWDSAP")) or 1.0),
                "teff": _safe_float(h0.get("TEFF")),
                "radius_rsun": _safe_float(h0.get("RADIUS")),
                "time": t,
                "flux": f,
            }
    except Exception as exc:
        return {"available": False, "error": str(exc)[:140]}


def fetch_multiband_sky_image(ra: float, dec: float, band: str = "dss2", fov: float = 0.05) -> bytes:
    """Fetch cached real astronomical sky image across 4 bands: dss2 (optical), 2mass (NIR), allwise (MIR), galex (UV)."""
    hips_map = {
        "dss2": "CDS/P/DSS2/color",
        "2mass": "CDS/P/2MASS/color",
        "allwise": "CDS/P/allWISE/color",
        "galex": "CDS/P/GALEXGR6_7/NUV",
    }
    bkey = band.lower() if band.lower() in hips_map else "dss2"
    cfile = SKY_CACHE / f"sky_{ra:.4f}_{dec:.4f}_{bkey}.jpg"
    if cfile.exists() and cfile.stat().st_size > 1000:
        return cfile.read_bytes()

    with httpx.Client(timeout=15.0, follow_redirects=True, headers=HEADERS) as client:
        r = client.get(
            CDS_HIPS_URL,
            params={
                "hips": hips_map[bkey],
                "ra": f"{ra:.6f}",
                "dec": f"{dec:.6f}",
                "fov": f"{fov:.4f}",
                "width": 260,
                "height": 260,
                "format": "jpg",
            },
        )
        r.raise_for_status()
        cfile.write_bytes(r.content)
        return r.content
