"""6 Exotic & Rule-Breaker Detectors across TESS + Gaia + NEOWISE/AllWISE + HEASARC."""

from __future__ import annotations

from typing import Any
import numpy as np
from astropy.timeseries import LombScargle


def _robust_sigma(x: np.ndarray) -> float:
    if len(x) < 5:
        return 1e-3
    d = np.diff(x)
    mad = float(np.median(np.abs(d - np.median(d))))
    return max(1.4826 * mad / np.sqrt(2.0), 1e-6)


def detect_upward_symmetric_lensing(time: np.ndarray, flux: np.ndarray) -> dict[str, Any]:
    """Search for symmetric upward Paczynski microlensing / self-lensing BH-WD peaks (rejecting asymmetric flares)."""
    if len(time) < 200:
        return {"detected": False, "peak_snr": 0.0}

    med = float(np.median(flux))
    sig = _robust_sigma(flux)
    # Remove slow drift with coarse rolling median
    win = max(51, min(401, (len(flux) // 25) * 2 + 1))
    pad = win // 2
    padded = np.pad(flux, pad, mode="edge")
    # Fast strided/cumulative box baseline approximation via decimated interp
    idx = np.arange(len(flux))
    coarse_idx = idx[:: max(1, win // 4)]
    coarse_med = np.array([np.median(flux[max(0, i - pad) : min(len(flux), i + pad)]) for i in coarse_idx])
    base = np.interp(idx, coarse_idx, coarse_med)
    resid = flux - base

    # Look for sustained upward peaks (> 4.5 sigma for >= 4 consecutive cadences)
    up = resid > (4.5 * sig)
    best = {"detected": False, "peak_snr": 0.0, "symmetry_score": 0.0, "t_peak": None, "duration_hr": 0.0}
    i, n = 0, len(flux)
    while i < n:
        if up[i]:
            j = i
            while j < n and up[j]:
                j += 1
            if (j - i) >= 4:
                seg = resid[i:j]
                pk_rel = int(np.argmax(seg))
                pk_abs = i + pk_rel
                snr = float(seg[pk_rel] / sig)
                # Compare left vs right rise/decay duration around peak
                left_len = max(1, pk_rel)
                right_len = max(1, (j - 1) - pk_rel)
                sym_ratio = min(left_len, right_len) / max(left_len, right_len)
                dur_hr = float((time[j - 1] - time[i]) * 24.0)
                # True lensing bells are symmetric (sym_ratio >= 0.45) and not razor-sharp 5-min flares
                if sym_ratio >= 0.45 and dur_hr >= 0.35 and snr > best["peak_snr"]:
                    best = {
                        "detected": snr >= 7.0,
                        "peak_snr": round(snr, 2),
                        "symmetry_score": round(float(sym_ratio), 2),
                        "t_peak": round(float(time[pk_abs]), 4),
                        "duration_hr": round(dur_hr, 2),
                    }
            i = j
        else:
            i += 1
    return best


def detect_asteroseismic_and_dip_anomalies(time: np.ndarray, flux: np.ndarray) -> dict[str, Any]:
    """Measure high-frequency asteroseismic excess (Hawking-star / compact-core indicator) & Boyajian/exocomet dip asymmetry."""
    if len(time) < 200:
        return {"available": False}

    sig = _robust_sigma(flux)
    med = float(np.median(flux))
    resid = flux - med

    # 1. Downward dip asymmetry & depth variability (exocomet / disintegrating planet / Boyajian's Star)
    deep_dips = resid < (-4.5 * sig)
    dip_depths = []
    asym_scores = []
    i, n = 0, len(flux)
    while i < n:
        if deep_dips[i]:
            j = i
            while j < n and deep_dips[j]:
                j += 1
            if (j - i) >= 3:
                seg = -resid[i:j]
                pk = int(np.argmax(seg))
                dip_depths.append(float(seg[pk]))
                l_len = max(1, pk)
                r_len = max(1, (j - 1) - pk)
                asym_scores.append(abs(r_len - l_len) / max(r_len + l_len, 1))
            i = j
        else:
            i += 1

    depth_cv = float(np.std(dip_depths) / (np.mean(dip_depths) + 1e-9)) if len(dip_depths) >= 3 else 0.0
    max_asym = float(np.max(asym_scores)) if asym_scores else 0.0

    # 2. High-frequency Lomb-Scargle power (0.5 - 24 cycles/day -> pulsations / asteroseismology)
    stride = max(1, len(time) // 4000)
    t_s, f_s = time[::stride], resid[::stride]
    freqs = np.linspace(0.5, 24.0, 1200)
    pw = LombScargle(t_s, f_s).power(freqs)
    hf_peak_power = float(np.max(pw))
    hf_peak_freq_cpd = float(freqs[int(np.argmax(pw))])

    # 3. Skewness & Kurtosis (heavy tails = non-Gaussian exotic variability)
    std_r = float(np.std(resid)) + 1e-9
    skew = float(np.mean((resid / std_r) ** 3))
    kurt = float(np.mean((resid / std_r) ** 4)) - 3.0

    return {
        "available": True,
        "rms_ppm": round(std_r * 1e6, 1),
        "n_deep_dip_events": len(dip_depths),
        "dip_depth_cv": round(depth_cv, 3),
        "dip_max_asymmetry": round(max_asym, 3),
        "hf_oscillation_power": round(hf_peak_power, 4),
        "hf_peak_freq_cpd": round(hf_peak_freq_cpd, 2),
        "skewness": round(skew, 3),
        "excess_kurtosis": round(kurt, 2),
    }


def evaluate_exotic_hypotheses(
    gaia: dict[str, Any],
    wise: dict[str, Any],
    heasarc: dict[str, Any],
    mast: dict[str, Any],
    lensing: dict[str, Any],
    ts_anom: dict[str, Any],
) -> tuple[int, str, list[dict[str, Any]]]:
    """Synthesize all 5 space-mission axes into Exotic Anomaly Score (0-100) and scientific hypotheses."""
    hypotheses: list[dict[str, Any]] = []
    score = 0

    # 1. Silent Black Hole / Compact Companion (Gaia RUWE + High-Energy X/Gamma)
    ruwe = gaia.get("ruwe")
    aen = gaia.get("astrometric_excess_noise") or 0.0
    he_found = bool(heasarc.get("found"))
    if (ruwe is not None and ruwe > 1.45) or aen > 0.8 or he_found:
        pts = 0
        reasons = []
        if ruwe is not None and ruwe > 1.45:
            pts += 22 if ruwe > 2.5 else 14
            reasons.append(f"Gaia RUWE={ruwe:.2f} (>1.45: çözülmemiş ağır yoldaş/yalpalama)")
        if aen > 0.8:
            pts += 10
            reasons.append(f"Astrometrik fazlalık gürültüsü={aen:.2f} mas")
        if he_found:
            pts += 28
            mnames = ", ".join(m["mission"] for m in heasarc.get("matches", []))
            reasons.append(f"Yüksek enerjili karşılık saptandı: {mnames}")
        score += pts
        hypotheses.append(
            {
                "code": "COMPACT_OBJECT_OR_SILENT_BH",
                "title_tr": "Sessiz Kara Delik / Kompakt Yoldaş (Nötron Yıldızı / X-Işını İkilisi)",
                "strength": "YÜKSEK" if pts >= 25 else "ORTA",
                "points": pts,
                "evidence_tr": " · ".join(reasons),
            }
        )

    # 2. Upward Symmetric Lensing (PBH Dark Matter Microlensing / Self-Lensing BH-WD)
    if lensing.get("detected"):
        pts = 30
        score += pts
        hypotheses.append(
            {
                "code": "PBH_OR_SELF_LENSING",
                "title_tr": "Yukarı Simetrik Merceklenme (İlkel Kara Delik / Öz-Merceklenme Adayı)",
                "strength": "YÜKSEK",
                "points": pts,
                "evidence_tr": f"TESS akısında simetrik yukarı parlama çanı (SNR={lensing['peak_snr']}σ, simetri={lensing['symmetry_score']}, süre={lensing['duration_hr']} sa).",
            }
        )

    # 3. Hypervelocity / Runaway Star (Gaia 3D/Tangential velocity > 150 km/s)
    v_space = gaia.get("v_3d_kms") or gaia.get("v_tan_kms")
    if v_space is not None and v_space > 120.0:
        pts = 24 if v_space > 200.0 else 14
        score += pts
        hypotheses.append(
            {
                "code": "HYPERVELOCITY_RUNAWAY",
                "title_tr": "Yüksek Hızlı / Kaçak Yıldız (Süpernova veya Kara Delik Fırlatması)",
                "strength": "YÜKSEK" if v_space > 200.0 else "ORTA",
                "points": pts,
                "evidence_tr": f"Gaia uzay hızı ≈ {v_space:.1f} km/s (standart galaktik disk hızının çok üzerinde).",
            }
        )

    # 4. Mid-Infrared Excess / Dust Collision / AGN-Quasar (NASA NEOWISE / AllWISE)
    w1_w2 = wise.get("w1_minus_w2")
    w1_w3 = wise.get("w1_minus_w3")
    ir_var = bool(wise.get("ir_variable"))
    if (w1_w2 is not None and w1_w2 > 0.35) or (w1_w3 is not None and w1_w3 > 1.2) or ir_var:
        pts = 0
        reasons = []
        if w1_w2 is not None and w1_w2 > 0.35:
            pts += 22 if w1_w2 > 0.7 else 14
            reasons.append(f"AllWISE W1−W2 = {w1_w2:.2f} mag (sıcak toz / AGN / birikme diski)")
        if w1_w3 is not None and w1_w3 > 1.2:
            pts += 16
            reasons.append(f"AllWISE W1−W3 = {w1_w3:.2f} mag (yoğun enkaz / gezegen çarpışma tozu)")
        if ir_var:
            pts += 12
            reasons.append(f"Kızılötesi değişkenlik bayrağı aktif (var_flg={wise.get('var_flg')})")
        score += pts
        hypotheses.append(
            {
                "code": "IR_EXCESS_DUST_OR_AGN",
                "title_tr": "Kızılötesi Enkaz Diski / Gezegen Çarpışması / Aktif Çekirdek",
                "strength": "YÜKSEK" if pts >= 22 else "ORTA",
                "points": pts,
                "evidence_tr": " · ".join(reasons),
            }
        )

    # 5. Boyajian's Star / Exocomet / Disintegrating Planet (Asymmetric or Variable-Depth Dips)
    if ts_anom.get("available"):
        cv = ts_anom.get("dip_depth_cv", 0.0)
        asym = ts_anom.get("dip_max_asymmetry", 0.0)
        skew = ts_anom.get("skewness", 0.0)
        kurt = ts_anom.get("excess_kurtosis", 0.0)
        if (cv > 0.35 and ts_anom.get("n_deep_dip_events", 0) >= 3) or (skew < -1.5 and kurt > 8.0):
            pts = 22
            score += pts
            hypotheses.append(
                {
                    "code": "EXOCOMET_OR_BOYAJIAN_DIPPER",
                    "title_tr": "Düzensiz / Asimetrik Sönme (Öte-Kuyrukluyıldız, Parçalanan Gezegen veya Boyajian Tipi)",
                    "strength": "YÜKSEK",
                    "points": pts,
                    "evidence_tr": f"Derinlik oynaklığı CV={cv:.2f}, asimetri={asym:.2f}, çarpıklık={skew:.2f}, basıklık={kurt:.1f}.",
                }
            )

        # 6. Asteroseismic / Hawking-Star / Pulsation Outlier
        hf_pow = ts_anom.get("hf_oscillation_power", 0.0)
        mg = gaia.get("mg_abs")
        bprp = gaia.get("bp_rp")
        hr_outlier = (mg is not None and bprp is not None and bprp > 1.0 and mg < 2.0)  # luminous red giant / red straggler zone
        if hf_pow > 0.15 or hr_outlier:
            pts = 14 if (hf_pow > 0.15 and hr_outlier) else 9
            score += pts
            hypotheses.append(
                {
                    "code": "ASTEROSEISMIC_HR_OUTLIER",
                    "title_tr": "İç Yapı / Evrim Sapması (Asterosismoloji, Zonklama veya Hawking-Yıldızı İnceleme Adayı)",
                    "strength": "ORTA",
                    "points": pts,
                    "evidence_tr": f"Yüksek frekanslı TESS salınım gücü={hf_pow:.3f} (@ {ts_anom.get('hf_peak_freq_cpd')} devir/g)"
                    + (f" · Gaia HR: M_G={mg:.2f}, BP−RP={bprp:.2f}" if mg is not None else ""),
                }
            )

    score = int(min(100, score))
    if score >= 45:
        pclass = "EXOTIC_HIGH_PRIORITY"
    elif score >= 20:
        pclass = "RULE_BREAKER_CANDIDATE"
    else:
        pclass = "STANDARD_BASELINE"

    return score, pclass, hypotheses
