"""Real 4-Band Astronomical Image Computer-Vision Analyzer (DSS2 Optical, 2MASS NIR, AllWISE MIR, GALEX UV).

Detects directly from downloaded sky-plate pixel arrays:
1. Twin / double cores (gravitational lensing twins, close binaries, superluminal pair-creation geometry)
2. Morphological elongation / jet / nebulosity (2nd-moment inertia tensor ellipticity)
3. Cross-band IR-bright / Optical-faint hidden objects (dust-enshrouded stars, obscured AGNs, collision debris)
4. Cross-band optical-vs-IR centroid offset (off-axis companion or dusty outflow)
"""

from __future__ import annotations

import io
import time
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter

from .missions import fetch_multiband_sky_image
from .registry import record_site_activity


def _decode_gray(img_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(img_bytes)).convert("L")
    return np.asarray(img, dtype=np.float64) / 255.0


def _analyze_single_band(arr: np.ndarray) -> dict[str, Any]:
    h, w = arr.shape
    cy0, cx0 = h // 2, w // 2
    # Crop central 90x90 region (~1 arcmin around target)
    r_box = min(45, cy0, cx0)
    sub = arr[cy0 - r_box : cy0 + r_box, cx0 - r_box : cx0 + r_box]
    bg = float(np.median(sub))
    mad = float(np.median(np.abs(sub - bg)))
    sig = max(1.4826 * mad, 0.015)

    smooth = gaussian_filter(sub - bg, sigma=1.4)
    snr_map = smooth / sig
    peak_snr = float(np.max(snr_map))

    # 1. Detect distinct local peaks (> 5 sigma) inside central 60x60 (~40 arcsec)
    c_half = min(30, sub.shape[0] // 2)
    sc = snr_map.shape[0] // 2
    inner = snr_map[sc - c_half : sc + c_half, sc - c_half : sc + c_half]
    loc_max = (inner == maximum_filter(inner, size=9)) & (inner > 5.0)
    ys, xs = np.where(loc_max)
    peaks = sorted([(float(inner[y, x]), int(x - c_half), int(y - c_half)) for y, x in zip(ys, xs)], reverse=True)

    # 2. Central flux-weighted centroid & 2nd-moment ellipticity (jet / elongation / nebula)
    pos = np.clip(inner, 0.0, None)
    mask_sig = inner > max(3.0, 0.25 * peak_snr)
    if np.sum(mask_sig) >= 5:
        yy, xx = np.mgrid[-c_half:c_half, -c_half:c_half]
        w_pix = pos[mask_sig]
        w_sum = float(np.sum(w_pix)) + 1e-9
        mx = float(np.sum(xx[mask_sig] * w_pix) / w_sum)
        my = float(np.sum(yy[mask_sig] * w_pix) / w_sum)
        ixx = float(np.sum(((xx[mask_sig] - mx) ** 2) * w_pix) / w_sum)
        iyy = float(np.sum(((yy[mask_sig] - my) ** 2) * w_pix) / w_sum)
        ixy = float(np.sum(((xx[mask_sig] - mx) * (yy[mask_sig] - my)) * w_pix) / w_sum)
        cov = np.array([[ixx, ixy], [ixy, iyy]])
        eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-6))
        ellipticity = float(1.0 - np.sqrt(eigvals[0] / eigvals[1]))
        extended_px = int(np.sum(mask_sig))
    else:
        mx, my, ellipticity, extended_px = 0.0, 0.0, 0.0, 0

    return {
        "peak_snr": round(peak_snr, 2),
        "n_central_peaks": len(peaks),
        "twin_core": len(peaks) >= 2 and peaks[1][0] >= 0.45 * peaks[0][0],
        "ellipticity": round(ellipticity, 3),
        "extended_area_px": extended_px,
        "centroid_dx_px": round(mx, 2),
        "centroid_dy_px": round(my, 2),
    }


def analyze_multiband_images(ra: float, dec: float) -> dict[str, Any]:
    """Download/cache 4-band sky images and run real pixel-level CV morphology & cross-band anomaly checks."""
    t0_cv = time.time()
    bands = ("dss2", "2mass", "allwise", "galex")
    metrics: dict[str, Any] = {}
    for b in bands:
        try:
            raw = fetch_multiband_sky_image(ra, dec, band=b, fov=0.05)
            arr = _decode_gray(raw)
            metrics[b] = _analyze_single_band(arr)
        except Exception as exc:
            metrics[b] = {"error": str(exc)[:90], "peak_snr": 0.0, "n_central_peaks": 0, "ellipticity": 0.0}

    flags: list[dict[str, Any]] = []
    opt = metrics.get("dss2", {})
    mir = metrics.get("allwise", {})
    uv = metrics.get("galex", {})

    # 1. Twin / double optical or NIR core
    if opt.get("twin_core") or metrics.get("2mass", {}).get("twin_core"):
        flags.append(
            {
                "code": "CV_TWIN_CORE",
                "title_tr": "Görsel Çift Çekirdek / Yakın İkiz Yapı (Merceklenme veya Yakın Çift)",
                "points": 16,
                "evidence_tr": f"Optik/Yakın-IR görüntüde merkezde birbirine yakın güçlü ikiz pik saptandı (DSS2 pik={opt.get('n_central_peaks',0)}).",
            }
        )

    # 2. Strong morphological elongation / jet / nebulosity
    max_ellip = max(opt.get("ellipticity", 0.0), mir.get("ellipticity", 0.0))
    if max_ellip > 0.42 and max(opt.get("extended_area_px", 0), mir.get("extended_area_px", 0)) >= 35:
        flags.append(
            {
                "code": "CV_ELONGATED_JET_OR_NEBULA",
                "title_tr": "Görsel Uzama / Jet / Toz Bulutsusu Morfolojisi",
                "points": 14,
                "evidence_tr": f"Piksel 2. moment eliptikliği yüksek (e={max_ellip:.2f}) — jet, galaksi diski veya genişleyen toz zarfı imzası.",
            }
        )

    # 3. IR-bright / Optical-faint hidden dusty source
    if mir.get("peak_snr", 0.0) >= 8.0 and opt.get("peak_snr", 0.0) < 4.0:
        flags.append(
            {
                "code": "CV_IR_HIDDEN_SOURCE",
                "title_tr": "Optikte Sönük / Kızılötesinde Parlak Gizli Cisim",
                "points": 22,
                "evidence_tr": f"AllWISE orta-kızılötesinde parlak (SNR={mir.get('peak_snr')}), ancak DSS2 optikte çok sönük (SNR={opt.get('peak_snr')}) — tozla örtülü yıldız/AGN.",
            }
        )

    # 4. Optical vs IR centroid shift (off-axis dust or blended exotic neighbor)
    if opt.get("peak_snr", 0.0) >= 5.0 and mir.get("peak_snr", 0.0) >= 5.0:
        dx = float(mir.get("centroid_dx_px", 0.0) - opt.get("centroid_dx_px", 0.0))
        dy = float(mir.get("centroid_dy_px", 0.0) - opt.get("centroid_dy_px", 0.0))
        shift_px = float(np.hypot(dx, dy))
        if shift_px >= 4.5:
            flags.append(
                {
                    "code": "CV_CROSSBAND_OFFSET",
                    "title_tr": "Optik–Kızılötesi Merkez Kayması (Bantlar Arası Çelişki)",
                    "points": 12,
                    "evidence_tr": f"AllWISE kızılötesi merkezi, DSS2 optik merkezinden {shift_px:.1f} piksel kayık.",
                }
            )

    v_score = sum(f["points"] for f in flags)
    try:
        record_site_activity(
            "CDS_HIPS_VISION",
            f"RA {ra:.3f}°, Dec {dec:.3f}°",
            "4-Bant Piksel CV (DSS2 · 2MASS · AllWISE · GALEX)",
            f"e_max={max_ellip:.2f}, DSS2_SNR={opt.get('peak_snr',0)}, bayrak={len(flags)} (+{v_score})",
            coords_or_query=f"RA {ra:.3f}°, Dec {dec:.3f}°",
            score_or_prob=v_score,
            latency_ms=(time.time() - t0_cv) * 1000.0,
            status="AKTİF",
            hit=len(flags) > 0,
        )
    except Exception:
        pass
    return {
        "available": True,
        "bands": metrics,
        "vision_flags": flags,
        "vision_score": v_score,
    }
