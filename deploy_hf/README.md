---
title: Cosmos Multi-Satellite Anomaly Observatory
emoji: 🔭
colorFrom: slate
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Çoklu-Uydu Kozmik Anomali Gözlemevi (HF 16 GB RAM + Kaggle Tasarruf Köprüsü)

Bu Space, **iki katmanlı ücretsiz bulut mimarisi** ile çalışır:
1. **Genel Tarama (Hugging Face Spaces — 16 GB RAM, 0 GPU Kotası):** TESS + ESA Gaia + NASA AllWISE/NEOWISE + HEASARC X/Gama-ışını + 4 dalga boylu gökyüzü fotoğrafları ile genel tarama ve hızlı eleme yapar.
2. **Tasarruflu Derin İnceleme (Kaggle API):** Yalnızca şüpheli / kural-kırıcı (`puan >= 20`) hedefleri Kaggle API (`KAGGLE_API_TOKEN` Space Secret üzerinden) ile buluta gönderir; böylece Kaggle kotasının %95+'ı korunur.

## 3 Adımda Yayınlama
1. [huggingface.co/new-space](https://huggingface.co/new-space) üzerinden **Docker (Blank)**, **CPU Basic (16 GB RAM — Ücretsiz)** seçerek yeni bir Space oluşturun.
2. Space ayarlarından (**Settings -> Variables and secrets**) `KAGGLE_API_TOKEN` ve `KAGGLE_USERNAME` (`ecesuaslan`) değerlerini ekleyin.
3. `d:\mitau\cosmos_anomaly_engine\` içindeki `cosmos_engine/` klasörünü ve `deploy_hf/Dockerfile`, `deploy_hf/requirements.txt` dosyalarını Space deposuna yükleyin (`Dockerfile` kök dizinde olacak şekilde).
