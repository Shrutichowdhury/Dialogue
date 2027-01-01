# DialogVox Studio v3 — Zero-Key Multi-Voice SRT to Speech

16 natural Hindi & Hinglish voice presets (Edge-TTS Neural + Offline Piper ONNX), interactive Voice Audition Gallery, automatic SRT speaker detection, and stereo Master WAV export — zero API keys required.

Optimized for **Render Free Tier** (512 MB RAM) using lazy single-model Piper ONNX loading and single-threaded runtime settings.

## Deploy on Render (Free)
1. Upload `app.py`, `Dockerfile`, `requirements.txt`, `render.yaml`, and `README.md` to a new GitHub repository.
2. Open [dashboard.render.com](https://dashboard.render.com) → **New +** → **Web Service** (or **Blueprint**).
3. Connect your GitHub repo, select **Docker** runtime and **Free** plan, then click **Deploy**.
4. Your app will be live at `https://<service-name>.onrender.com`.

## Run Locally
```bash
pip install -r requirements.txt
python app.py
# Open http://localhost:10000
```
