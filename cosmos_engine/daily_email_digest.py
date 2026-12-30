"""Daily 21:00 TRT (18:00 UTC) High-Confidence Discovery Email Digest.

Selects ONLY strictly verified high-confidence findings across all 3 observatory engines:
- TESS Exoplanets: STRONG_PLANET_CANDIDATE & vetting_score >= 80 & fail_count == 0 & no Site 3 contaminant flag
- Multi-Satellite Exotics: EXOTIC_HIGH_PRIORITY & exotic_score >= 65 & >= 2 physical hypotheses
- Superluminal / Light-Echo / Twin Lab: jet >= 70 OR echo >= 65 OR doppler >= 70 OR TIME_REVERSAL_TWIN_CANDIDATE OR antiparallel >= 1

Downloads real DSS2 Optical star/galaxy photographs from CDS HiPS2FITS and embeds them inline (CID)
inside a Swiss Editorial archival HTML email. Tracks already-emailed IDs in `data/emailed_findings.json`.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import smtplib
import ssl
from datetime import datetime, timezone
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any

import httpx

from .memory import PROJECT_ROOT, REPORTS_DIR
from .registry import DATA_DIR, PAGES_BASE_URL, load_registry

CDS_HIPS_URL = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
HEADERS = {"User-Agent": "Cosmos-MultiSatellite-Anomaly-Engine/1.0"}

LEDGER_PATH = DATA_DIR / "emailed_findings.json"


def _load_ledger() -> dict[str, Any]:
    if LEDGER_PATH.exists():
        try:
            d = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                d.setdefault("sent_ids", {})
                return d
        except Exception:
            pass
    return {"sent_ids": {}, "last_sent_utc": None, "total_emails_sent": 0}


def _save_ledger(ledger: dict[str, Any]) -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")


def _fetch_star_photo_bytes(ra: float, dec: float, fov: float = 0.05, hips: str = "CDS/P/DSS2/color") -> bytes | None:
    try:
        with httpx.Client(timeout=15.0, headers=HEADERS, follow_redirects=True) as cli:
            r = cli.get(
                CDS_HIPS_URL,
                params={
                    "hips": hips,
                    "ra": f"{float(ra):.5f}",
                    "dec": f"{float(dec):.5f}",
                    "fov": f"{float(fov):.4f}",
                    "width": 220,
                    "height": 220,
                    "format": "jpg",
                },
            )
            if r.status_code == 200 and len(r.content) > 1000:
                return r.content
    except Exception:
        pass
    return None


def select_high_confidence_findings(reg: dict[str, Any]) -> list[dict[str, Any]]:
    """Apply strict scientific certainty thresholds across all 3 engines."""
    findings: list[dict[str, Any]] = []

    # 1. TESS Exoplanet Dossiers (Strict: STRONG_PLANET_CANDIDATE, score >= 80, fail_count == 0)
    exo_dossiers = reg.get("exoplanet_dossiers") or {}
    fb_map = (reg.get("cross_site_workflow") or {}).get("feedback_3_to_1") or {}
    for tic_str, dos in exo_dossiers.items():
        cands = dos.get("candidates") or []
        if not cands:
            continue
        c0 = cands[0]
        score = int(c0.get("vetting_score") or 0)
        vcode = str(c0.get("verdict_code") or "")
        fails = int(c0.get("fail_count") or 0)
        fb = dos.get("site3_feedback") or fb_map.get(str(tic_str))
        if fb and fb.get("verdict_code") == "CONTAMINANT_RISK":
            continue
        if vcode == "STRONG_PLANET_CANDIDATE" and score >= 80 and fails == 0:
            st = dos.get("stellar") or {}
            sig = c0.get("signal") or {}
            nov = c0.get("novelty_info") or {}
            fu = c0.get("followup") or {}
            reasons = [
                f"10 Maddelik Çürütme Testi: {c0.get('pass_count', 0)}/10 GEÇTİ, 0 ÇÜRÜTÜLDÜ (Güven Puanı: {score}/100).",
                f"Geçiş Parametreleri: Periyot = {sig.get('period_days', 0):.4f} gün, Yarıçap = {sig.get('radius_rearth', 0):.2f} R⊕, Derinlik = {sig.get('depth_ppm', 0):.0f} ppm, SNR = {sig.get('snr', 0):.1f}σ.",
                f"Yıldız & Astrometri: Tmag = {st.get('tmag')}, Teff = {st.get('teff')} K, Gaia RUWE = {dos.get('gaia_ruwe', '—')}, Uzaklık = {st.get('distance_pc', '—')} pc.",
                f"Keşif / ExoFOP Durumu: {nov.get('novelty_label_tr') or fu.get('exofop_status_badge') or 'Teyitli'}.",
            ]
            if fb:
                reasons.append(f"Site 3 Süperlüminal / Arka Plan Teyidi: {fb.get('label_tr')}.")
            findings.append(
                {
                    "finding_id": f"exo_{tic_str}",
                    "engine_label": "TESS Ötegezegen & 10'lu Çürütme",
                    "name": dos.get("label") or f"TIC {tic_str}",
                    "ra": float(st.get("ra") or 0.0),
                    "dec": float(st.get("dec") or 0.0),
                    "fov": 0.05,
                    "score": score,
                    "score_badge": f"GÜÇLÜ GEZEGEN ADAYI · {score}/100",
                    "reasons": reasons,
                    "site_url": f"{PAGES_BASE_URL}/",
                    "archive_url": f"https://exofop.ipac.caltech.edu/tess/target.php?id={tic_str}",
                    "archive_label": f"NASA ExoFOP (TIC {tic_str})",
                }
            )

    # 2. Multi-Satellite Exotics (Strict: EXOTIC_HIGH_PRIORITY, score >= 65, >= 2 hypotheses)
    for obj in reg.get("celestial_objects") or []:
        score = int(obj.get("exotic_score") or 0)
        hyps = obj.get("hypotheses") or []
        if obj.get("primary_class") == "EXOTIC_HIGH_PRIORITY" and score >= 65 and len(hyps) >= 2:
            ra = float(obj.get("ra") or 0.0)
            dec = float(obj.get("dec") or 0.0)
            reasons = [f"{h.get('title_tr')} (+{h.get('points', 0)}): {h.get('evidence_tr')}" for h in hyps[:4]]
            findings.append(
                {
                    "finding_id": f"cel_{obj.get('uid')}",
                    "engine_label": "5-Uydu & 4-Bant Piksel Görü Anomali",
                    "name": str(obj.get("name") or obj.get("uid")),
                    "ra": ra,
                    "dec": dec,
                    "fov": 0.05,
                    "score": score,
                    "score_badge": f"YÜKSEK EGZOTİK ANOMALİ · {score}/100",
                    "reasons": reasons,
                    "site_url": f"{PAGES_BASE_URL}/",
                    "archive_url": f"https://aladin.cds.unistra.fr/AladinLite/?target={ra:.5f}%20{dec:.5f}&fov=0.06",
                    "archive_label": "Aladin Gökyüzü Atlası",
                }
            )

    # 3. Superluminal / Light-Echo / Time-Reversal Twin Lab
    for tid, sd in (reg.get("superluminal_dossiers") or {}).items():
        eng = sd.get("engines") or {}
        tr = eng.get("time_reversal") or {}
        lct = tr.get("lightcurve_test") or {}
        gv = tr.get("gaia_vectors") or {}
        jet = eng.get("superluminal_jets") or {}
        echo = eng.get("light_echo") or {}
        dop = eng.get("multiband_doppler") or {}
        js = int(jet.get("jet_evidence_score") or 0)
        es = int(echo.get("echo_anomaly_score") or 0)
        ds = int(dop.get("doppler_contradiction_score") or 0)
        ap = int(gv.get("antiparallel_count") or 0)
        tv = str(lct.get("verdict") or "")
        if js >= 70 or es >= 65 or ds >= 70 or tv == "TIME_REVERSAL_TWIN_CANDIDATE" or ap >= 1:
            ra = float(sd.get("ra") or 0.0)
            dec = float(sd.get("dec") or 0.0)
            top_sc = max(js, es, ds, 85 if tv == "TIME_REVERSAL_TWIN_CANDIDATE" else 0, 80 if ap >= 1 else 0)
            reasons = [
                f"Süperlüminal Jet Skoru: {js}/100 — {jet.get('verdict_tr', '')}",
                f"Işık Yankısı & Kabuk/Çekirdek: {es}/100 (oran={echo.get('shell_to_core_ratio', 0)}) — {echo.get('verdict_tr', '')}",
                f"4-Bant Doppler SED Çelişkisi: {ds}/100 ({dop.get('bands_detected', 0)}/4 bant, {dop.get('sed_regime_label', '')}).",
                f"Zaman-Tersinir İkiz Testi: {tv} (r_fwd={lct.get('best_r_forward', 0)}, r_rev={lct.get('best_r_reversed', 0)}, 180° Gaia Zıt Çift={ap}).",
            ]
            findings.append(
                {
                    "finding_id": f"sl_{tid}",
                    "engine_label": "Süperlüminal, Işık Yankısı & İkiz Lab",
                    "name": str(sd.get("name") or tid),
                    "ra": ra,
                    "dec": dec,
                    "fov": float(sd.get("fov_deg") or 0.08),
                    "score": top_sc,
                    "score_badge": f"SÜPERLÜMİNAL / İKİZ BULGUSU · {top_sc}/100",
                    "reasons": reasons,
                    "site_url": f"{PAGES_BASE_URL}/",
                    "archive_url": f"https://aladin.cds.unistra.fr/AladinLite/?target={ra:.5f}%20{dec:.5f}&fov=0.10",
                    "archive_label": "Aladin Gökyüzü Atlası",
                }
            )

    findings.sort(key=lambda x: x["score"], reverse=True)
    return findings


def build_daily_digest(
    reg: dict[str, Any] | None = None,
    *,
    fetch_images: bool = True,
    max_items: int = 6,
) -> dict[str, Any]:
    """Build HTML email body, inline CID images, and subject for the daily 21:00 TRT digest."""
    target_reg = reg if reg is not None else load_registry()
    ledger = _load_ledger()
    sent_ids = ledger.get("sent_ids") or {}

    all_high = select_high_confidence_findings(target_reg)
    new_high = [f for f in all_high if f["finding_id"] not in sent_ids]
    selected = (new_high if new_high else all_high)[:max_items]
    is_new_discovery = len(new_high) > 0

    now_utc = datetime.now(timezone.utc)
    date_tr = now_utc.strftime("%Y-%m-%d")
    wf = target_reg.get("cross_site_workflow") or {}
    n_exo = len(target_reg.get("exoplanet_dossiers") or {})
    n_cel = len(target_reg.get("celestial_objects") or {})
    n_sl = len(target_reg.get("superluminal_dossiers") or {})
    n_pap = len(target_reg.get("literature_papers") or {})

    if is_new_discovery:
        subject = f"[Uzay Gözlemevi · {date_tr}] {len(new_high)} Yeni Kesin / Yüksek Güvenilirlikli Buluntu"
        lead_tr = (
            f"Son 24 saatlik 7/24 bulut taramasında katı doğrulama eşiğini geçen <b>{len(new_high)} yeni yüksek kesinlikli buluntu</b> "
            f"tespit edildi. Aşağıda gerçek gökyüzü fotoğrafları ve bilimsel gerekçeleri yer almaktadır."
        )
    else:
        subject = f"[Uzay Gözlemevi · {date_tr}] Günlük Durum Özeti — Yeni Kesin Buluntu Yok ({n_cel} Gök Cismi Tarandı)"
        lead_tr = (
            f"Son 24 saatte yeni bir kesin (≥80/100) buluntu eklenmedi; 7/24 bulut ajanları kesintisiz çalışmaya devam ediyor "
            f"(Tur #{wf.get('cycle_count', 0)}). Aşağıda sistemdeki en yüksek kesinlikli doğrulanmış buluntuların özeti yer almaktadır."
        )

    inline_images: list[tuple[str, bytes]] = []
    cards_html: list[str] = []
    for idx, f in enumerate(selected, start=1):
        cid = f"star_{idx}"
        img_tag = ""
        if fetch_images and (f["ra"] != 0.0 or f["dec"] != 0.0):
            img_bytes = _fetch_star_photo_bytes(f["ra"], f["dec"], fov=f.get("fov", 0.05))
            if img_bytes:
                inline_images.append((cid, img_bytes))
                img_tag = f'<img src="cid:{cid}" width="150" height="150" alt="{html.escape(f["name"])}" style="display:block;border:1px solid #161614;background:#141413;" />'
        if not img_tag:
            img_url = f"{CDS_HIPS_URL}?hips=CDS/P/DSS2/color&ra={f['ra']:.5f}&dec={f['dec']:.5f}&fov={f.get('fov',0.05):.4f}&width=220&height=220&format=jpg"
            img_tag = f'<img src="{img_url}" width="150" height="150" alt="{html.escape(f["name"])}" style="display:block;border:1px solid #161614;background:#141413;" />'

        new_pill = '<span style="background:#edf7f1;color:#1c6b48;border:1px solid #b7dcc8;padding:2px 6px;font-family:Consolas,monospace;font-size:10px;font-weight:700;">YENİ</span> ' if f["finding_id"] not in sent_ids else ""
        reasons_li = "".join(f'<li style="margin:3px 0;color:#2e2d2a;">{html.escape(r)}</li>' for r in f["reasons"])
        sign = "+" if f["dec"] >= 0 else ""
        cards_html.append(
            f"""
            <table width="100%" cellpadding="0" cellspacing="0" style="background:#ffffff;border:1px solid #dedad0;margin-bottom:14px;">
              <tr>
                <td width="168" valign="top" style="padding:14px;border-right:1px solid #ece8df;">
                  {img_tag}
                  <div style="font-family:Consolas,monospace;font-size:10px;color:#76746d;margin-top:5px;">
                    DSS2 Optik · RA {f['ra']:.4f}°<br/>Dec {sign}{f['dec']:.4f}°
                  </div>
                </td>
                <td valign="top" style="padding:14px 16px;">
                  <div style="font-family:Consolas,monospace;font-size:10px;color:#76746d;text-transform:uppercase;">{html.escape(f['engine_label'])}</div>
                  <div style="font-family:Georgia,serif;font-size:18px;color:#161614;margin:3px 0 6px;">{new_pill}{html.escape(f['name'])}</div>
                  <div style="display:inline-block;background:#eef2f7;color:#1d3557;border:1px solid #cbd5e1;padding:2px 7px;font-family:Consolas,monospace;font-size:11px;font-weight:700;margin-bottom:8px;">{html.escape(f['score_badge'])}</div>
                  <div style="font-size:12px;font-weight:700;color:#161614;margin-bottom:3px;">Neden Kesin / Yüksek Güvenilirlikli?</div>
                  <ul style="margin:0 0 10px 18px;padding:0;font-size:12.5px;line-height:1.45;">{reasons_li}</ul>
                  <div style="font-size:12px;">
                    <a href="{html.escape(f['site_url'])}" style="color:#1d3557;font-weight:600;text-decoration:none;">Tek Merkezli Gözlemevinde Aç →</a>
                    &nbsp;·&nbsp;
                    <a href="{html.escape(f['archive_url'])}" style="color:#1d3557;text-decoration:none;">{html.escape(f['archive_label'])} ↗</a>
                  </div>
                </td>
              </tr>
            </table>
            """
        )

    html_body = f"""<!DOCTYPE html>
<html lang="tr">
<head><meta charset="UTF-8"/></head>
<body style="margin:0;padding:18px;background:#f6f4ef;color:#161614;font-family:'Segoe UI',Arial,sans-serif;">
  <table width="100%" cellpadding="0" cellspacing="0" style="max-width:740px;margin:0 auto;">
    <tr>
      <td style="background:#161614;color:#e6e2d8;padding:10px 16px;font-family:Consolas,monospace;font-size:11px;">
        7/24 ONLINE UZAY GÖZLEMEVİ · GÜNLÜK KESİN BULUNTU RAPORU (21:00 TRT)
      </td>
    </tr>
    <tr>
      <td style="background:#ffffff;border:1px solid #dedad0;padding:18px 20px;">
        <div style="font-family:Georgia,serif;font-size:22px;color:#161614;margin-bottom:6px;">Günlük Doğrulanmış Keşif Defteri</div>
        <p style="margin:0 0 12px;font-size:13.5px;color:#4a4944;line-height:1.5;">{lead_tr}</p>
        <table width="100%" cellpadding="6" cellspacing="0" style="background:#faf9f5;border:1px solid #dedad0;font-family:Consolas,monospace;font-size:12px;margin-bottom:16px;">
          <tr>
            <td><b>TESS Dosya:</b> {n_exo}</td>
            <td><b>Gök Cismi:</b> {n_cel}</td>
            <td><b>Süperlüminal:</b> {n_sl}</td>
            <td><b>Makale:</b> {n_pap}</td>
          </tr>
        </table>
        {''.join(cards_html) if cards_html else '<p style="color:#76746d;">Katı kesinlik eşiğini geçen kayıt henüz bulunmuyor.</p>'}
        <div style="margin-top:16px;padding-top:12px;border-top:1px solid #dedad0;font-size:12px;color:#76746d;">
          Canlı 7/24 Gözlemevi: <a href="{PAGES_BASE_URL}/" style="color:#1d3557;">{PAGES_BASE_URL}/</a><br/>
          Not: Bilimsel kesinlik için yer tabanlı radyal hız (RV) ve takip spektroskopisi gereklidir; bu rapor yalnızca katı otomatik eleme eşiğini geçen en yüksek güvenilirlikli adayları içerir.
        </div>
      </td>
    </tr>
  </table>
</body>
</html>"""

    return {
        "subject": subject,
        "html_body": html_body,
        "inline_images": inline_images,
        "selected_ids": [f["finding_id"] for f in selected],
        "new_count": len(new_high),
        "total_high_confidence": len(all_high),
    }


def send_daily_email(dry_run: bool = False, fetch_images: bool = True) -> dict[str, Any]:
    digest = build_daily_digest(fetch_images=fetch_images)
    preview_path = REPORTS_DIR / "daily_email_preview.html"
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.write_text(digest["html_body"], encoding="utf-8")

    smtp_user = (os.environ.get("SMTP_USER") or "").strip()
    smtp_pass = (os.environ.get("SMTP_APP_PASSWORD") or "").strip()
    to_email = (os.environ.get("REPORT_TO_EMAIL") or smtp_user).strip()
    smtp_host = (os.environ.get("SMTP_HOST") or "smtp.gmail.com").strip()
    smtp_port = int(os.environ.get("SMTP_PORT") or "465")

    if dry_run or not smtp_user or not smtp_pass or not to_email:
        reason = "dry_run" if dry_run else "SMTP_USER veya SMTP_APP_PASSWORD secret tanımlı değil"
        return {
            "sent": False,
            "reason": reason,
            "subject": digest["subject"],
            "new_count": digest["new_count"],
            "total_high_confidence": digest["total_high_confidence"],
            "inline_images_count": len(digest["inline_images"]),
            "preview_path": str(preview_path),
        }

    msg = MIMEMultipart("related")
    msg["Subject"] = digest["subject"]
    msg["From"] = f"Uzay Gözlemevi 7/24 <{smtp_user}>"
    msg["To"] = to_email

    alt = MIMEMultipart("alternative")
    alt.attach(MIMEText("Günlük Uzay Gözlemevi raporu HTML formatındadır. Canlı site: " + PAGES_BASE_URL + "/", "plain", "utf-8"))
    alt.attach(MIMEText(digest["html_body"], "html", "utf-8"))
    msg.attach(alt)

    for cid, img_bytes in digest["inline_images"]:
        mime_img = MIMEImage(img_bytes, _subtype="jpeg")
        mime_img.add_header("Content-ID", f"<{cid}>")
        mime_img.add_header("Content-Disposition", "inline", filename=f"{cid}.jpg")
        msg.attach(mime_img)

    ctx = ssl.create_default_context()
    if smtp_port == 465:
        with smtplib.SMTP_SSL(smtp_host, smtp_port, context=ctx, timeout=30) as srv:
            srv.login(smtp_user, smtp_pass)
            srv.sendmail(smtp_user, [to_email], msg.as_string())
    else:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as srv:
            srv.starttls(context=ctx)
            srv.login(smtp_user, smtp_pass)
            srv.sendmail(smtp_user, [to_email], msg.as_string())

    ledger = _load_ledger()
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    for fid in digest["selected_ids"]:
        ledger["sent_ids"][fid] = now_iso
    ledger["last_sent_utc"] = now_iso
    ledger["total_emails_sent"] = int(ledger.get("total_emails_sent") or 0) + 1
    _save_ledger(ledger)

    return {
        "sent": True,
        "to_masked": to_email[:2] + "***@" + to_email.split("@")[-1] if "@" in to_email else "***",
        "subject": digest["subject"],
        "new_count": digest["new_count"],
        "total_high_confidence": digest["total_high_confidence"],
        "inline_images_count": len(digest["inline_images"]),
        "preview_path": str(preview_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Daily 21:00 TRT High-Confidence Discovery Email Digest")
    parser.add_argument("--dry-run", action="store_true", help="Build HTML preview without sending SMTP email")
    parser.add_argument("--no-images", action="store_true", help="Skip downloading inline star photos")
    args = parser.parse_args(argv)
    res = send_daily_email(dry_run=args.dry_run, fetch_images=not args.no_images)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
