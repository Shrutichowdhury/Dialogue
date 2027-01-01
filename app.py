```python
"""DialogVox Studio v3 — Fully Responsive (All OS & Screen Sizes) Render Free-Tier Server."""
import gc
import os
import re
import json
import uuid
import shutil
import time
import wave
import asyncio
import subprocess
import threading
import tempfile
import urllib.request
from typing import Dict, Any

import numpy as np
import soundfile as sf
import librosa
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse
from pydantic import BaseModel

# -------------------------------------------------------------------------
# 1. Ungated Piper Hindi ONNX Models (Direct HTTPS, Zero HF Token)
# -------------------------------------------------------------------------
VOICES_DIR = os.path.abspath("piper_hindi_voices")
os.makedirs(VOICES_DIR, exist_ok=True)

PIPER_BASE_MODELS = {
    "rohan": {
        "onnx_url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/hi/hi_IN/rohan/medium/hi_IN-rohan-medium.onnx",
        "json_url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/hi/hi_IN/rohan/medium/hi_IN-rohan-medium.onnx.json",
    },
    "priyamvada": {
        "onnx_url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/hi/hi_IN/priyamvada/medium/hi_IN-priyamvada-medium.onnx",
        "json_url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/hi/hi_IN/priyamvada/medium/hi_IN-priyamvada-medium.onnx.json",
    },
    "pratham": {
        "onnx_url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/hi/hi_IN/pratham/medium/hi_IN-pratham-medium.onnx",
        "json_url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/hi/hi_IN/pratham/medium/hi_IN-pratham-medium.onnx.json",
    },
}

def _download_file(url: str, dest: str):
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)

for _key, _info in PIPER_BASE_MODELS.items():
    _info["onnx_path"] = os.path.join(VOICES_DIR, f"{_key}.onnx")
    _info["json_path"] = os.path.join(VOICES_DIR, f"{_key}.onnx.json")
    _download_file(_info["onnx_url"], _info["onnx_path"])
    _download_file(_info["json_url"], _info["json_path"])

# Lazy single-model loader keeps memory safely under Render Free's 512 MB RAM limit
LOADED_PIPER_VOICES = {}
SAMPLE_RATE = 24000
USE_PYTHON_API = True

def _get_piper_voice(model_key: str):
    if model_key in LOADED_PIPER_VOICES:
        return LOADED_PIPER_VOICES[model_key]
    LOADED_PIPER_VOICES.clear()
    gc.collect()
    try:
        from piper_tts import PiperVoice
    except ImportError:
        from piper import PiperVoice
    info = PIPER_BASE_MODELS[model_key]
    v = PiperVoice.load(info["onnx_path"], config_path=info["json_path"])
    LOADED_PIPER_VOICES[model_key] = v
    return v

# -------------------------------------------------------------------------
# 2. Unified 16-Voice Studio Catalog (Zero API Keys / Zero HF Tokens!)
# -------------------------------------------------------------------------
VOICE_CATALOG = {
    "edge_madhur_natural":    {"engine": "edge", "model": "hi-IN-MadhurNeural",           "pitch": "+0Hz",  "rate": "+0%",  "gender": "M", "tag": "Lead / Natural",     "group": "Ultra-Natural Neural (Edge-TTS)", "label": "Madhur — Natural Hindi Male"},
    "edge_madhur_deep":       {"engine": "edge", "model": "hi-IN-MadhurNeural",           "pitch": "-16Hz", "rate": "-6%",  "gender": "M", "tag": "Deep / Dramatic",    "group": "Ultra-Natural Neural (Edge-TTS)", "label": "Madhur Deep — Authority Male"},
    "edge_madhur_narrator":   {"engine": "edge", "model": "hi-IN-MadhurNeural",           "pitch": "-8Hz",  "rate": "-10%", "gender": "M", "tag": "Story / Calm",       "group": "Ultra-Natural Neural (Edge-TTS)", "label": "Madhur Calm — Storyteller Male"},
    "edge_madhur_youth":      {"engine": "edge", "model": "hi-IN-MadhurNeural",           "pitch": "+12Hz", "rate": "+6%",  "gender": "M", "tag": "Youth / Energetic",  "group": "Ultra-Natural Neural (Edge-TTS)", "label": "Madhur Youth — Energetic Male"},
    "edge_swara_natural":     {"engine": "edge", "model": "hi-IN-SwaraNeural",            "pitch": "+0Hz",  "rate": "+0%",  "gender": "F", "tag": "Lead / Warm",        "group": "Ultra-Natural Neural (Edge-TTS)", "label": "Swara — Warm Hindi Female"},
    "edge_swara_soft":        {"engine": "edge", "model": "hi-IN-SwaraNeural",            "pitch": "-8Hz",  "rate": "-9%",  "gender": "F", "tag": "Soft / Emotional",   "group": "Ultra-Natural Neural (Edge-TTS)", "label": "Swara Soft — Calm Female"},
    "edge_swara_bright":      {"engine": "edge", "model": "hi-IN-SwaraNeural",            "pitch": "+14Hz", "rate": "+6%",  "gender": "F", "tag": "Young / Lively",     "group": "Ultra-Natural Neural (Edge-TTS)", "label": "Swara Bright — Lively Female"},
    "edge_prabhat_hinglish":  {"engine": "edge", "model": "en-IN-PrabhatNeural",          "pitch": "+0Hz",  "rate": "+0%",  "gender": "M", "tag": "Indian Eng / News",  "group": "Ultra-Natural Neural (Edge-TTS)", "label": "Prabhat — Indian English Male"},
    "edge_neerja_hinglish":   {"engine": "edge", "model": "en-IN-NeerjaNeural",           "pitch": "+0Hz",  "rate": "+0%",  "gender": "F", "tag": "Indian Eng / Clear", "group": "Ultra-Natural Neural (Edge-TTS)", "label": "Neerja — Indian English Female"},
    "edge_neerja_expressive": {"engine": "edge", "model": "en-IN-NeerjaExpressiveNeural", "pitch": "+0Hz",  "rate": "+0%",  "gender": "F", "tag": "Expressive / Eng",   "group": "Ultra-Natural Neural (Edge-TTS)", "label": "Neerja Expressive — Indian Eng"},
    "piper_rohan":            {"engine": "piper", "model": "rohan",      "pitch_shift": 0.0,  "gender": "M", "tag": "Offline / Natural", "group": "Offline Local (Piper ONNX · MIT)", "label": "Rohan — Offline Hindi Male"},
    "piper_rohan_warm":       {"engine": "piper", "model": "rohan",      "pitch_shift": -1.1, "gender": "M", "tag": "Offline / Deep",    "group": "Offline Local (Piper ONNX · MIT)", "label": "Rohan Warm — Offline Deeper Male"},
    "piper_priyamvada":       {"engine": "piper", "model": "priyamvada", "pitch_shift": 0.0,  "gender": "F", "tag": "Offline / Clear",   "group": "Offline Local (Piper ONNX · MIT)", "label": "Priyamvada — Offline Hindi Female"},
    "piper_priyamvada_soft":  {"engine": "piper", "model": "priyamvada", "pitch_shift": -0.9, "gender": "F", "tag": "Offline / Soft",    "group": "Offline Local (Piper ONNX · MIT)", "label": "Priyamvada Soft — Calm Female"},
    "piper_pratham":          {"engine": "piper", "model": "pratham",    "pitch_shift": 0.0,  "gender": "M", "tag": "Offline / Crisp",   "group": "Offline Local (Piper ONNX · MIT)", "label": "Pratham — Offline Hindi Male"},
    "piper_pratham_deep":     {"engine": "piper", "model": "pratham",    "pitch_shift": -1.5, "gender": "M", "tag": "Offline / Elder",   "group": "Offline Local (Piper ONNX · MIT)", "label": "Pratham Deep — Bold/Elder Male"},
}

MALE_DEFAULTS = ["edge_madhur_natural", "edge_madhur_deep", "edge_madhur_youth", "edge_madhur_narrator", "piper_rohan", "piper_pratham"]
FEMALE_DEFAULTS = ["edge_swara_natural", "edge_swara_soft", "edge_swara_bright", "piper_priyamvada"]

DEFAULT_SPEAKER_PRESETS = {
    "Rahul":  {"voice_id": "edge_madhur_natural", "speed": 1.0, "pitch_shift": 0.0, "pan": -0.25, "gain": 1.0},
    "Neha":   {"voice_id": "edge_swara_natural",  "speed": 1.0, "pitch_shift": 0.0, "pan":  0.00, "gain": 1.0},
    "Vikram": {"voice_id": "edge_madhur_deep",    "speed": 1.0, "pitch_shift": 0.0, "pan":  0.25, "gain": 1.05},
}

USER_SAMPLE_SRT = """00:00:01,000 --> 00:00:03,000
<dialog voice='Rahul'>क्या तुमने दरवाज़ा बंद कर दिया?</dialog>
00:00:03,000 --> 00:00:05,000
<dialog voice='Neha'>हाँ, मैंने दरवाज़ा बंद कर दिया है।</dialog>
00:00:05,000 --> 00:00:07,500
<dialog voice='Vikram'>बहुत अच्छा, अब हमें आगे बढ़ना चाहिए।</dialog>
00:00:07,500 --> 00:00:09,500
<dialog voice='Rahul'>लेकिन मुझे यहाँ कुछ गड़बड़ लग रही है।</dialog>
00:00:09,500 --> 00:00:12,000
<dialog voice='Neha'>तुम चिंता मत करो, सब ठीक हो जाएगा।</dialog>
00:00:12,000 --> 00:00:14,500
<dialog voice='Vikram'>हमें जल्दी फैसला लेना होगा।</dialog>
00:00:14,500 --> 00:00:17,000
<dialog voice='Rahul'>ठीक है, हम अभी यहाँ से निकलते हैं।</dialog>
00:00:17,000 --> 00:00:19,000
<dialog voice='Vikram'>चलो, मेरे पीछे आओ।</dialog>"""

# -------------------------------------------------------------------------
# 3. SRT Parser, Dual-Engine TTS & Stereo Mastering Engine
# -------------------------------------------------------------------------
OUTPUT_DIR = os.path.abspath("dialogvox_outputs")
CUES_DIR = os.path.join(OUTPUT_DIR, "cues")
PREVIEWS_DIR = os.path.join(OUTPUT_DIR, "previews")
os.makedirs(CUES_DIR, exist_ok=True)
os.makedirs(PREVIEWS_DIR, exist_ok=True)
MASTER_WAV_PATH = os.path.join(OUTPUT_DIR, "dialogvox_master.wav")

_SYNTH_LOCK = threading.Lock()

TIME_RE = re.compile(r"(\d{1,2}:\d{2}(?::\d{2})?[.,]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}(?::\d{2})?[.,]\d{1,3})")
DIALOG_RE = re.compile(r"<dialog\b([^>]*)>([\s\S]*?)</dialog>", re.IGNORECASE)
VOICE_ATTR_RE = re.compile(r"(?:voice|speaker)\s*=\s*['\"]([^'\"]+)['\"]", re.IGNORECASE)

def ts_to_ms(ts: str) -> int:
    clean = ts.strip().replace(".", ",")
    parts = clean.split(":")
    h = m = s = ms = 0
    if len(parts) == 3:
        h, m = int(parts[0]), int(parts[1])
        sp = parts[2].split(",")
        s = int(sp[0])
        ms = int((sp[1] if len(sp) > 1 else "0").ljust(3, "0")[:3])
    elif len(parts) == 2:
        m = int(parts[0])
        sp = parts[1].split(",")
        s = int(sp[0])
        ms = int((sp[1] if len(sp) > 1 else "0").ljust(3, "0")[:3])
    return ((h * 3600 + m * 60 + s) * 1000) + ms

def parse_srt_dialog(raw_text: str):
    lines = raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    cues = []
    i = 0
    cue_id = 1
    while i < len(lines):
        line = lines[i].strip()
        m = TIME_RE.search(line)
        if m:
            start_ms = ts_to_ms(m.group(1))
            end_ms = max(start_ms + 250, ts_to_ms(m.group(2)))
            i += 1
            body_lines = []
            while i < len(lines):
                nxt = lines[i].strip()
                if not nxt:
                    i += 1
                    break
                if TIME_RE.search(nxt):
                    break
                if nxt.isdigit() and i + 1 < len(lines) and TIME_RE.search(lines[i + 1].strip()):
                    break
                body_lines.append(nxt)
                i += 1
            body = " ".join(body_lines).strip()
            dm = DIALOG_RE.search(body)
            voice, text = "Narrator", body
            if dm:
                attrs, text = dm.group(1), dm.group(2).strip()
                vm = VOICE_ATTR_RE.search(attrs)
                if vm:
                    voice = vm.group(1).strip()
            elif ":" in body:
                left, right = body.split(":", 1)
                if 1 <= len(left.strip()) <= 24:
                    voice, text = left.strip(), right.strip()
            if text:
                cues.append({
                    "id": cue_id,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "voice": voice,
                    "text": text,
                })
                cue_id += 1
        else:
            i += 1
    cues.sort(key=lambda c: c["start_ms"])
    return cues

def is_female_name(name: str) -> bool:
    l = name.lower()
    return any(k in l for k in [
        "neha", "priya", "divya", "rani", "ananya", "pooja", "sita", "meera",
        "maya", "kavya", "diya", "nisha", "isha", "anushka", "swara", "neerja",
        "priyamvada", "mom", "mother", "maa", "sister", "didi", "female", "girl", "woman", "aunty"
    ])

def auto_assign_voice_id(speaker_name: str, idx: int) -> str:
    if speaker_name in DEFAULT_SPEAKER_PRESETS:
        return DEFAULT_SPEAKER_PRESETS[speaker_name]["voice_id"]
    if is_female_name(speaker_name):
        return FEMALE_DEFAULTS[idx % len(FEMALE_DEFAULTS)]
    return MALE_DEFAULTS[idx % len(MALE_DEFAULTS)]

def _synth_edge_raw(text: str, model_name: str, pitch_hz: str = "+0Hz", rate_pct: str = "+0%") -> tuple:
    import edge_tts
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
        tmp_mp3 = tf.name
    try:
        async def _go():
            comm = edge_tts.Communicate(text, model_name, pitch=pitch_hz, rate=rate_pct)
            await asyncio.wait_for(comm.save(tmp_mp3), timeout=18.0)
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(_go())
        finally:
            try:
                loop.close()
            except Exception:
                pass
        wav, sr = librosa.load(tmp_mp3, sr=SAMPLE_RATE, mono=True)
        return wav.astype(np.float32), sr
    finally:
        if os.path.exists(tmp_mp3):
            os.remove(tmp_mp3)

def _synth_piper_raw(text: str, model_key: str, speed: float = 1.0) -> tuple:
    model_key = model_key if model_key in PIPER_BASE_MODELS else "rohan"
    length_scale = max(0.55, min(1.8, 1.0 / max(0.5, float(speed))))
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_wav = tf.name
    try:
        if USE_PYTHON_API:
            try:
                v = _get_piper_voice(model_key)
                with wave.open(tmp_wav, "wb") as wf:
                    try:
                        from piper.config import SynthesisConfig
                        v.synthesize_wav(text, wf, syn_config=SynthesisConfig(length_scale=length_scale))
                    except Exception:
                        v.synthesize(text, wf, length_scale=length_scale)
            except Exception:
                info = PIPER_BASE_MODELS[model_key]
                subprocess.run(
                    ["piper", "--model", info["onnx_path"], "--config", info["json_path"],
                     "--length_scale", str(length_scale), "--output_file", tmp_wav],
                    input=text.encode("utf-8"), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45
                )
        else:
            info = PIPER_BASE_MODELS[model_key]
            subprocess.run(
                ["piper", "--model", info["onnx_path"], "--config", info["json_path"],
                 "--length_scale", str(length_scale), "--output_file", tmp_wav],
                input=text.encode("utf-8"), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45
            )
        wav, sr = sf.read(tmp_wav, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SAMPLE_RATE:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
        return wav, SAMPLE_RATE
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)

def _combine_rate_pct(base_rate_str: str, speed_mult: float) -> str:
    base = int(base_rate_str.replace("%", "").replace("+", "") or "0")
    extra = int(round((float(speed_mult) - 1.0) * 100))
    total = max(-45, min(60, base + extra))
    return f"{total:+d}%"

def _process_audio(wav: np.ndarray, sr: int, pitch_shift: float, slot_ms: int, auto_fit: bool, max_stretch: float = 1.45):
    if wav.size > 0:
        trimmed, _ = librosa.effects.trim(wav, top_db=34.0)
        if trimmed.size > int(0.08 * sr):
            wav = trimmed
    if abs(float(pitch_shift)) >= 0.1 and wav.size > 512:
        wav = librosa.effects.pitch_shift(wav, sr=sr, n_steps=float(pitch_shift))
    peak = float(np.max(np.abs(wav))) if wav.size else 1.0
    if peak > 1e-5:
        wav = (wav / peak) * 0.9
    raw_dur_ms = int(round(len(wav) / sr * 1000))
    stretch = 1.0
    if auto_fit and slot_ms > 250 and raw_dur_ms > slot_ms * 1.03:
        stretch = min(max_stretch, raw_dur_ms / float(slot_ms))
        if stretch > 1.02 and wav.size > int(0.15 * sr):
            try:
                wav = librosa.effects.time_stretch(wav, rate=stretch)
            except Exception:
                pass
    fade = min(len(wav) // 4, int(0.008 * sr))
    if fade > 0:
        wav[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        wav[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return wav, raw_dur_ms, stretch

def synthesize_cue(
    cue_id: int,
    text: str,
    speaker_name: str,
    voice_id: str = "",
    speed: float = 1.0,
    pitch_shift: float = 0.0,
    slot_ms: int = 0,
    auto_fit: bool = True,
    out_path: str = None,
):
    if not voice_id or voice_id not in VOICE_CATALOG:
        voice_id = auto_assign_voice_id(speaker_name, 0)
    clean_text = (text or "").strip()
    if not clean_text or not re.search(r"[\w\u0900-\u097F]", clean_text):
        dur_ms = max(200, min(1500, int(slot_ms or 300)))
        silent = np.zeros(int(SAMPLE_RATE * dur_ms / 1000.0), dtype=np.float32)
        target = out_path or os.path.join(CUES_DIR, f"cue_{cue_id}.wav")
        sf.write(target, silent, SAMPLE_RATE, subtype="PCM_16")
        return {
            "cue_id": cue_id, "voice_id": voice_id, "engine": "silence",
            "path": target, "raw_dur_ms": dur_ms, "duration_ms": dur_ms,
            "stretch_factor": 1.0, "gen_time_sec": 0.01, "sample_rate": SAMPLE_RATE,
        }
    text = clean_text
    vcfg = VOICE_CATALOG[voice_id]
    t0 = time.time()
    fallback_used = False

    with _SYNTH_LOCK:
        if vcfg["engine"] == "edge":
            try:
                rate_str = _combine_rate_pct(vcfg["rate"], speed)
                wav, sr = _synth_edge_raw(text, vcfg["model"], pitch_hz=vcfg["pitch"], rate_pct=rate_str)
                total_pitch = float(pitch_shift)
            except Exception as e:
                print(f"[Fallback to Offline Piper for cue {cue_id}: {e}]")
                fb_key = "priyamvada" if vcfg["gender"] == "F" else "rohan"
                wav, sr = _synth_piper_raw(text, fb_key, speed=speed)
                total_pitch = float(pitch_shift)
                fallback_used = True
        else:
            wav, sr = _synth_piper_raw(text, vcfg["model"], speed=speed)
            total_pitch = float(pitch_shift) + float(vcfg.get("pitch_shift", 0.0))

    wav, raw_dur_ms, stretch = _process_audio(wav, sr, total_pitch, slot_ms, auto_fit)
    target = out_path or os.path.join(CUES_DIR, f"cue_{cue_id}.wav")
    sf.write(target, wav.astype(np.float32), sr, subtype="PCM_16")
    return {
        "cue_id": cue_id,
        "voice_id": voice_id,
        "engine": "piper_fallback" if fallback_used else vcfg["engine"],
        "path": target,
        "raw_dur_ms": raw_dur_ms,
        "duration_ms": int(round(len(wav) / sr * 1000)),
        "stretch_factor": round(stretch, 2),
        "gen_time_sec": round(time.time() - t0, 3),
        "sample_rate": sr,
    }

def mix_master_wav(
    cues: list,
    speaker_cfg: dict = None,
    out_path: str = MASTER_WAV_PATH,
    cues_dir: str = None,
    progress_cb=None,
):
    """Unlimited-duration chunked disk-streaming stereo mixer (<2 MB RAM even for 10+ hours)."""
    speaker_cfg = speaker_cfg or {}
    cues_dir = cues_dir or CUES_DIR
    if not cues:
        raise ValueError("No cues provided to mix.")

    entries = []
    max_end_samples = 0
    for c in cues:
        path = os.path.join(cues_dir, f"cue_{c['id']}.wav")
        if not os.path.exists(path):
            continue
        try:
            info = sf.info(path)
        except Exception:
            continue
        dur_samples = int(round(info.frames * (SAMPLE_RATE / float(info.samplerate)))) if info.samplerate != SAMPLE_RATE else int(info.frames)
        if dur_samples <= 0:
            continue
        s_pos = max(0, int(round(c["start_ms"] / 1000.0 * SAMPLE_RATE)))
        e_pos = s_pos + dur_samples
        slot_end = int(round((c["end_ms"] + 500) / 1000.0 * SAMPLE_RATE))
        max_end_samples = max(max_end_samples, e_pos + int(0.3 * SAMPLE_RATE), slot_end)

        sp = speaker_cfg.get(c["voice"], DEFAULT_SPEAKER_PRESETS.get(c["voice"], {}))
        pan = float(sp.get("pan", 0.0))
        gain = float(sp.get("gain", 1.0)) * 0.85  # Headroom prevents clipping without needing a 2-pass RAM buffer
        angle = (pan + 1.0) * (np.pi / 4.0)
        g_l = float(np.cos(angle)) * gain
        g_r = float(np.sin(angle)) * gain
        entries.append((s_pos, e_pos, path, g_l, g_r, int(info.samplerate)))

    if not entries:
        raise ValueError("No synthesized cue audio files found to mix.")

    entries.sort(key=lambda x: x[0])
    total_samples = max(max_end_samples, 1)
    chunk_samples = SAMPLE_RATE * 10  # 10-second stereo float32 buffer (~1.7 MB RAM)
    total_chunks = max(1, (total_samples + chunk_samples - 1) // chunk_samples)

    tmp_out = out_path + ".tmp"
    active = []
    next_idx = 0
    num_entries = len(entries)

    with sf.SoundFile(tmp_out, mode="w", samplerate=SAMPLE_RATE, channels=2, subtype="PCM_16", format="WAV") as out_f:
        for ch_i, ch_start in enumerate(range(0, total_samples, chunk_samples)):
            ch_end = min(total_samples, ch_start + chunk_samples)
            ch_len = ch_end - ch_start
            buf = np.zeros((ch_len, 2), dtype=np.float32)

            while next_idx < num_entries and entries[next_idx][0] < ch_end:
                active.append(entries[next_idx])
                next_idx += 1

            still_active = []
            for item in active:
                s_pos, e_pos, path, g_l, g_r, orig_sr = item
                if e_pos <= ch_start:
                    continue
                still_active.append(item)
                ov_start = max(ch_start, s_pos)
                ov_end = min(ch_end, e_pos)
                ov_len = ov_end - ov_start
                if ov_len <= 0:
                    continue
                try:
                    if orig_sr == SAMPLE_RATE:
                        with sf.SoundFile(path, mode="r") as cf:
                            cf.seek(ov_start - s_pos)
                            seg = cf.read(ov_len, dtype="float32", always_2d=False)
                    else:
                        wav, sr_read = sf.read(path, dtype="float32")
                        if wav.ndim > 1:
                            wav = wav.mean(axis=1)
                        wav = librosa.resample(wav, orig_sr=sr_read, target_sr=SAMPLE_RATE)
                        seg = wav[ov_start - s_pos : ov_end - s_pos]
                    if seg.ndim > 1:
                        seg = seg.mean(axis=1)
                    if seg.size == 0:
                        continue
                    b0 = ov_start - ch_start
                    b1 = b0 + min(ov_len, len(seg))
                    seg = seg[: b1 - b0]
                    buf[b0:b1, 0] += seg * g_l
                    buf[b0:b1, 1] += seg * g_r
                except Exception:
                    continue
            active = still_active

            # Soft-limiter keeps peaks clean without allocating full track in memory
            np.tanh(buf, out=buf)
            out_f.write(buf)

            if progress_cb and (ch_i % 2 == 0 or ch_i == total_chunks - 1):
                progress_cb((ch_i + 1) / float(total_chunks))

    os.replace(tmp_out, out_path)
    return {
        "path": out_path,
        "duration_ms": int(total_samples / SAMPLE_RATE * 1000),
        "sample_rate": SAMPLE_RATE,
        "channels": 2,
        "cues_mixed": num_entries,
    }


# -------------------------------------------------------------------------
# 3B. Persistent Background Job Manager (Survives Tab Switch / Tab Close)
# -------------------------------------------------------------------------
JOBS_DIR = os.path.abspath("render_jobs")
os.makedirs(JOBS_DIR, exist_ok=True)
_JOBS_LOCK = threading.Lock()
_JOB_CANCEL_EVENTS: Dict[str, threading.Event] = {}
_LATEST_JOB_FILE = os.path.join(JOBS_DIR, "latest_job.json")

def _atomic_write_json(path: str, data: dict):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)

def _job_dir(job_id: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "", job_id)
    return os.path.join(JOBS_DIR, safe)

def _read_job_state(job_id: str) -> dict:
    p = os.path.join(_job_dir(job_id), "state.json")
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def _write_job_state(job_id: str, state: dict):
    d = _job_dir(job_id)
    os.makedirs(d, exist_ok=True)
    state["updated_at"] = time.time()
    _atomic_write_json(os.path.join(d, "state.json"), state)
    _atomic_write_json(_LATEST_JOB_FILE, {"job_id": job_id, "updated_at": state["updated_at"]})

def _cleanup_old_jobs(keep_job_id: str):
    """Keep disk usage low on Render Free while keeping the latest job downloadable."""
    try:
        for name in os.listdir(JOBS_DIR):
            full = os.path.join(JOBS_DIR, name)
            if name == keep_job_id or name == "latest_job.json" or not os.path.isdir(full):
                continue
            st = _read_job_state(name)
            if st and st.get("status") in ("running", "mixing", "queued"):
                continue
            shutil.rmtree(full, ignore_errors=True)
    except Exception:
        pass

def _run_background_job(job_id: str, cues: list, speakers: dict, auto_fit: bool):
    jdir = _job_dir(job_id)
    j_cues_dir = os.path.join(jdir, "cues")
    j_master = os.path.join(jdir, "master.wav")
    os.makedirs(j_cues_dir, exist_ok=True)
    cancel_evt = _JOB_CANCEL_EVENTS[job_id]

    t_start = time.time()
    total = len(cues)
    durations = []
    est_per_cue = 2.6
    est_mix = max(2.0, (max(c["end_ms"] for c in cues) / 1000.0) / 120.0 * 3.0)

    state = {
        "job_id": job_id,
        "status": "running",
        "percent": 1,
        "total": total,
        "completed": 0,
        "current_index": 1,
        "current_voice": cues[0]["voice"] if cues else "",
        "stage": f"Starting background render ({total} cues)...",
        "elapsed_sec": 0.0,
        "eta_sec": round(total * est_per_cue + est_mix, 1),
        "master_ready": False,
        "master": None,
        "error": None,
        "failed_cues": 0,
        "total_duration_ms": int(max(c["end_ms"] for c in cues)) if cues else 0,
    }
    _write_job_state(job_id, state)

    try:
        for idx, c in enumerate(cues, start=1):
            if cancel_evt.is_set():
                state["status"] = "cancelled"
                state["stage"] = f"Cancelled at cue {idx - 1} of {total}."
                state["eta_sec"] = 0.0
                state["elapsed_sec"] = round(time.time() - t_start, 2)
                _write_job_state(job_id, state)
                return

            avg = (sum(durations[-25:]) / len(durations[-25:])) if durations else est_per_cue
            state["current_index"] = idx
            state["current_voice"] = c["voice"]
            state["stage"] = f"Generating cue #{idx} of {total} ({c['voice']})..."
            state["percent"] = max(1, int(((idx - 1) / total) * 88))
            state["elapsed_sec"] = round(time.time() - t_start, 2)
            state["eta_sec"] = round((total - idx + 1) * avg + est_mix, 1)
            _write_job_state(job_id, state)

            c_t0 = time.time()
            sp = speakers.get(c["voice"], {})
            slot_ms = max(250, c["end_ms"] - c["start_ms"])
            out_cue = os.path.join(j_cues_dir, f"cue_{c['id']}.wav")

            meta = None
            last_err = None
            for attempt in range(1):
                try:
                    meta = synthesize_cue(
                        cue_id=c["id"],
                        text=c["text"],
                        speaker_name=c["voice"],
                        voice_id=str(sp.get("voice_id", "")),
                        speed=float(sp.get("speed", 1.0)),
                        pitch_shift=float(sp.get("pitch_shift", 0.0)),
                        slot_ms=slot_ms,
                        auto_fit=auto_fit,
                        out_path=out_cue,
                    )
                    break
                except Exception as err:
                    last_err = err
                    time.sleep(0.5 * (attempt + 1))

            if meta is None:
                # Never kill a 1+ hour job because of one single transient cue error
                state["failed_cues"] = state.get("failed_cues", 0) + 1
                print(f"[Job {job_id} skipped cue {c['id']}: {last_err}]")
            else:
                durations.append(max(0.15, time.time() - c_t0))

            state["completed"] = idx
            avg = (sum(durations[-25:]) / len(durations[-25:])) if durations else est_per_cue
            state["percent"] = int((idx / total) * 88)
            state["elapsed_sec"] = round(time.time() - t_start, 2)
            state["eta_sec"] = round((total - idx) * avg + est_mix, 1)
            state["stage"] = f"Completed cue #{idx} of {total} ({c['voice']})"
            _write_job_state(job_id, state)

            if idx % 20 == 0:
                gc.collect()

        if cancel_evt.is_set():
            state["status"] = "cancelled"
            state["stage"] = "Cancelled before mixing."
            state["eta_sec"] = 0.0
            _write_job_state(job_id, state)
            return

        state["status"] = "mixing"
        state["stage"] = "Streaming stereo Master WAV to disk..."
        state["percent"] = 89
        state["elapsed_sec"] = round(time.time() - t_start, 2)
        state["eta_sec"] = round(est_mix, 1)
        _write_job_state(job_id, state)

        def _mix_cb(frac):
            pct = 89 + int(frac * 10)
            rem = max(0.5, (1.0 - frac) * est_mix)
            state["percent"] = min(99, pct)
            state["elapsed_sec"] = round(time.time() - t_start, 2)
            state["eta_sec"] = round(rem, 1)
            state["stage"] = f"Mixing stereo Master WAV ({int(frac * 100)}%)..."
            _write_job_state(job_id, state)

        master = mix_master_wav(cues, speaker_cfg=speakers, out_path=j_master, cues_dir=j_cues_dir, progress_cb=_mix_cb)

        # Also update default MASTER_WAV_PATH pointer safely via copy/replace
        try:
            shutil.copyfile(j_master, MASTER_WAV_PATH + ".tmp")
            os.replace(MASTER_WAV_PATH + ".tmp", MASTER_WAV_PATH)
        except Exception:
            pass

        # Clean up per-cue WAVs after master is built to free ephemeral disk space
        shutil.rmtree(j_cues_dir, ignore_errors=True)
        gc.collect()

        state["status"] = "completed"
        state["percent"] = 100
        state["master_ready"] = True
        state["master"] = master
        state["elapsed_sec"] = round(time.time() - t_start, 2)
        state["eta_sec"] = 0.0
        extra = f" ({state['failed_cues']} skipped)" if state.get("failed_cues") else ""
        state["stage"] = f"Master Stereo WAV ready!{extra}"
        _write_job_state(job_id, state)
    except Exception as e:
        state["status"] = "failed"
        state["error"] = str(e)
        state["stage"] = f"Render failed: {e}"
        state["elapsed_sec"] = round(time.time() - t_start, 2)
        state["eta_sec"] = 0.0
        _write_job_state(job_id, state)
    finally:
        with _JOBS_LOCK:
            _JOB_CANCEL_EVENTS.pop(job_id, None)

# -------------------------------------------------------------------------
# 4. Fully Responsive Cross-OS / All-Screen Frontend (320px -> 4K)
# -------------------------------------------------------------------------
FRONTEND_HTML = r"""<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <meta name="theme-color" content="#101520" />
  <meta name="apple-mobile-web-app-capable" content="yes" />
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
  <meta name="color-scheme" content="dark" />
  <title>DialogVox Studio v3 — SRT to Multi-Voice</title>
  <script src="https://cdn.tailwindcss.com/3.4.17"></script>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Noto+Sans+Devanagari:wght@400;500;600;700&display=swap" rel="stylesheet" />
  <style>
    :root {
      color-scheme: dark;
      --safe-top: env(safe-area-inset-top, 0px);
      --safe-bottom: env(safe-area-inset-bottom, 0px);
      --safe-left: env(safe-area-inset-left, 0px);
      --safe-right: env(safe-area-inset-right, 0px);
    }
    *, *::before, *::after { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
    html, body {
      margin: 0;
      padding: 0;
      width: 100%;
      max-width: 100vw;
      overflow-x: hidden;
      background: #090c12;
      color: #e6ecf5;
      font-family: 'Inter', 'Noto Sans Devanagari', 'Nirmala UI', 'Kohinoor Devanagari', 'Mangal', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      -webkit-font-smoothing: antialiased;
      text-rendering: optimizeLegibility;
    }
    body {
      min-height: 100vh;
      min-height: 100dvh;
      display: flex;
      flex-direction: column;
    }
    .font-mono { font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
    .font-deva { font-family: 'Noto Sans Devanagari', 'Nirmala UI', 'Kohinoor Devanagari', 'Mangal', 'Inter', sans-serif; }
    .safe-header {
      padding-top: var(--safe-top);
      padding-left: var(--safe-left);
      padding-right: var(--safe-right);
    }
    .safe-main {
      padding-left: max(0.75rem, var(--safe-left));
      padding-right: max(0.75rem, var(--safe-right));
      padding-bottom: calc(1rem + var(--safe-bottom));
    }
    @media (min-width: 640px) {
      .safe-main {
        padding-left: max(1.25rem, var(--safe-left));
        padding-right: max(1.25rem, var(--safe-right));
      }
    }
    /* Prevent iOS Safari auto-zoom on inputs < 16px */
    @media (max-width: 639px) {
      textarea, input[type="text"], select {
        font-size: 16px !important;
      }
    }
    /* Cross-browser styled range sliders (Chrome, Edge, Safari, Firefox) */
    input[type="range"] {
      -webkit-appearance: none;
      appearance: none;
      width: 100%;
      height: 6px;
      border-radius: 999px;
      background: #232e42;
      outline: none;
      cursor: pointer;
    }
    input[type="range"]::-webkit-slider-thumb {
      -webkit-appearance: none;
      appearance: none;
      width: 18px;
      height: 18px;
      border-radius: 50%;
      background: #38bdf8;
      border: 2px solid #090c12;
      box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.25);
    }
    input[type="range"]::-moz-range-thumb {
      width: 18px;
      height: 18px;
      border-radius: 50%;
      background: #38bdf8;
      border: 2px solid #090c12;
    }
    /* Native scrollbar polish */
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: #0d111a; }
    ::-webkit-scrollbar-thumb { background: #26334a; border-radius: 4px; }
    ::-webkit-scrollbar-thumb:hover { background: #364766; }
    /* Audio control sizing across OSes */
    audio { width: 100%; max-width: 100%; height: 38px; color-scheme: dark; }
    .voice-card-playing {
      border-color: #34d399 !important;
      box-shadow: 0 0 0 1px rgba(52,211,153,0.45), 0 0 20px rgba(16,185,129,0.18);
    }
    .no-scrollbar::-webkit-scrollbar { display: none; }
    .no-scrollbar { -ms-overflow-style: none; scrollbar-width: none; }
    @keyframes dv-shimmer {
      0% { background-position: 200% 0; }
      100% { background-position: -200% 0; }
    }
    .progress-bar-active {
      background: linear-gradient(90deg, #0284c7 0%, #38bdf8 40%, #10b981 60%, #0284c7 100%);
      background-size: 200% 100%;
      animation: dv-shimmer 2.2s linear infinite;
    }
  </style>
</head>
<body>
  <!-- Sticky Responsive Header (Mobile stacked / Desktop single-row) -->
  <header class="sticky top-0 z-30 bg-[#101520]/95 backdrop-blur border-b border-[#232e42] safe-header">
    <div class="max-w-7xl mx-auto px-3 sm:px-5 py-2.5 flex flex-wrap items-center justify-between gap-2.5">
      <!-- Brand -->
      <div class="flex items-center gap-2.5 min-w-0">
        <div class="w-8 h-8 rounded-lg bg-gradient-to-br from-emerald-500 to-sky-600 flex items-center justify-center font-bold text-white text-sm shrink-0 shadow-md shadow-emerald-500/20">DV</div>
        <div class="min-w-0">
          <h1 class="text-sm sm:text-base font-semibold text-white leading-tight truncate">DialogVox Studio v3</h1>
          <p class="text-[11px] text-emerald-400 font-mono truncate" id="backendStatus">16 Natural Zero-Key Voices · Audition Gallery</p>
        </div>
      </div>

      <!-- Desktop/Tablet Primary Actions -->
      <div class="flex items-center gap-2 shrink-0 w-full sm:w-auto">
        <div class="flex flex-1 sm:flex-none items-center gap-1 bg-[#090c12] p-1 rounded-lg border border-[#232e42]">
          <button id="tabStudio" type="button" class="flex-1 sm:flex-none px-3 py-1.5 min-h-[36px] sm:min-h-0 rounded-md bg-sky-600 text-white text-xs font-semibold transition whitespace-nowrap">SRT Studio</button>
          <button id="tabGallery" type="button" class="flex-1 sm:flex-none px-3 py-1.5 min-h-[36px] sm:min-h-0 rounded-md text-slate-300 hover:text-white text-xs font-semibold transition whitespace-nowrap">Voices (16)</button>
        </div>
        <button id="btnRenderAll" type="button" class="px-3.5 py-2 sm:py-1.5 min-h-[40px] sm:min-h-0 rounded-lg bg-emerald-600 hover:bg-emerald-500 active:scale-[0.98] text-white text-xs font-semibold transition whitespace-nowrap shrink-0">Render All</button>
      </div>
    </div>
  </header>

  <!-- Main Workspace -->
  <main class="flex-1 w-full max-w-7xl mx-auto pt-3 sm:pt-4 space-y-3 sm:space-y-4 safe-main">

    <!-- ======================= LIVE PROGRESS & ETA PANEL ======================= -->
    <div id="progressPanel" class="hidden rounded-xl bg-[#101520] border border-sky-500/40 p-3 sm:p-3.5 space-y-2.5 shadow-lg">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div class="flex items-center gap-2 min-w-0">
          <span id="progressDot" class="w-2.5 h-2.5 rounded-full bg-sky-400 animate-pulse shrink-0"></span>
          <span id="progressStage" class="text-xs sm:text-sm font-semibold text-white truncate">Preparing render...</span>
        </div>
        <div class="flex items-center gap-2 shrink-0">
          <span id="progressPercent" class="px-2.5 py-0.5 rounded-full text-xs sm:text-sm font-mono font-bold bg-sky-500/20 text-sky-300 border border-sky-500/40">0%</span>
        </div>
      </div>

      <div class="w-full h-3 sm:h-3.5 rounded-full bg-[#090c12] border border-[#232e42] overflow-hidden">
        <div id="progressBar" class="h-full w-0 rounded-full progress-bar-active transition-[width] duration-300 ease-out"></div>
      </div>

      <div class="flex flex-wrap items-center justify-between gap-2 text-[11px] sm:text-xs font-mono">
        <div class="flex flex-wrap items-center gap-x-3 gap-y-1 text-slate-300">
          <span id="progressCount">0 / 0</span>
          <span class="text-slate-500">·</span>
          <span id="progressElapsed">Elapsed: 00:00</span>
        </div>
        <div class="flex items-center gap-2">
          <div id="progressEta" class="font-semibold text-amber-300">Remaining: calculating...</div>
          <button id="btnCancelJob" type="button" class="hidden px-2 py-0.5 rounded-md bg-rose-600/20 hover:bg-rose-600/40 border border-rose-500/40 text-rose-300 text-[10px] font-semibold transition">Cancel</button>
        </div>
      </div>
      <div id="progressBgNote" class="hidden text-[10px] sm:text-[11px] text-slate-400">
        Runs in background on server — safe to switch tabs, minimize, or close this page and return later.
      </div>
    </div>

    <!-- ======================= VOICE GALLERY VIEW ======================= -->
    <section id="viewGallery" class="hidden space-y-3 sm:space-y-4">
      <div class="rounded-xl bg-[#101520] border border-[#232e42] p-3 sm:p-4 space-y-3">
        <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2.5">
          <div class="min-w-0">
            <h2 class="text-sm sm:text-base font-semibold text-white">Voice Audition Gallery</h2>
            <p class="text-xs text-slate-400">Preview every voice with your own Hindi line and assign it straight to any SRT speaker.</p>
          </div>
          <div class="flex items-center gap-2 shrink-0 w-full sm:w-auto">
            <button id="btnPreviewAll" type="button" class="flex-1 sm:flex-none px-3.5 py-2 sm:py-1.5 min-h-[40px] sm:min-h-0 rounded-lg bg-sky-600 hover:bg-sky-500 text-white text-xs font-semibold transition">Preview All</button>
            <button id="btnStopPreview" type="button" class="flex-1 sm:flex-none px-3.5 py-2 sm:py-1.5 min-h-[40px] sm:min-h-0 rounded-lg bg-[#161d2b] hover:bg-[#1e283a] border border-[#232e42] text-slate-200 text-xs font-semibold transition">Stop</button>
          </div>
        </div>

        <div class="flex flex-col lg:flex-row gap-2.5">
          <input id="gallerySampleText" type="text"
            value="नमस्ते! क्या तुमने दरवाज़ा बंद कर दिया? हमें अब आगे बढ़ना चाहिए।"
            class="w-full lg:flex-1 bg-[#090c12] border border-[#232e42] rounded-lg px-3 py-2.5 sm:py-2 text-sm text-slate-100 font-deva focus:outline-none focus:border-sky-500"
            placeholder="Type any Hindi or Hinglish sentence to test..." />
          <div class="flex items-center gap-1.5 overflow-x-auto no-scrollbar pb-0.5 shrink-0" id="galleryFilters">
            <button type="button" data-filter="all" class="filter-chip px-3 py-2 sm:py-1.5 rounded-lg text-xs font-medium bg-sky-600 text-white whitespace-nowrap shrink-0">All</button>
            <button type="button" data-filter="M" class="filter-chip px-3 py-2 sm:py-1.5 rounded-lg text-xs font-medium bg-[#161d2b] text-slate-300 border border-[#232e42] whitespace-nowrap shrink-0">Male</button>
            <button type="button" data-filter="F" class="filter-chip px-3 py-2 sm:py-1.5 rounded-lg text-xs font-medium bg-[#161d2b] text-slate-300 border border-[#232e42] whitespace-nowrap shrink-0">Female</button>
            <button type="button" data-filter="edge" class="filter-chip px-3 py-2 sm:py-1.5 rounded-lg text-xs font-medium bg-[#161d2b] text-slate-300 border border-[#232e42] whitespace-nowrap shrink-0">Edge Neural</button>
            <button type="button" data-filter="piper" class="filter-chip px-3 py-2 sm:py-1.5 rounded-lg text-xs font-medium bg-[#161d2b] text-slate-300 border border-[#232e42] whitespace-nowrap shrink-0">Offline Piper</button>
          </div>
        </div>
      </div>

      <div id="voiceGalleryGrid" class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3"></div>
    </section>

    <!-- ======================= SRT STUDIO VIEW ======================= -->
    <section id="viewStudio" class="space-y-3 sm:space-y-4">
      <!-- Master Stereo Player -->
      <div class="rounded-xl bg-[#101520] border border-[#232e42] p-3 sm:p-3.5 flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div class="space-y-0.5 min-w-0">
          <div class="text-xs font-semibold uppercase tracking-wider text-slate-200">Master Stereo Mixdown</div>
          <div id="masterMeta" class="text-[11px] text-slate-400 font-mono leading-snug">Paste any SRT below — speakers are detected automatically so you can assign a voice to each one.</div>
        </div>
        <div class="flex flex-col sm:flex-row items-stretch sm:items-center gap-2 w-full md:w-auto md:min-w-[380px] lg:min-w-[440px]">
          <div class="flex-1 min-w-0"><audio id="masterAudio" controls></audio></div>
          <a id="btnDownload" href="/api/download-master" download="dialogvox_master.wav"
            class="px-3.5 py-2 min-h-[40px] sm:min-h-[38px] rounded-lg bg-[#161d2b] hover:bg-[#1e283a] border border-emerald-500/40 text-emerald-300 text-xs font-semibold transition flex items-center justify-center whitespace-nowrap shrink-0">Download WAV</a>
        </div>
      </div>

      <!-- Main Responsive Split: SRT Input + Speaker Cast -->
      <div class="grid grid-cols-1 lg:grid-cols-12 gap-3 sm:gap-4">
        <div class="lg:col-span-5 rounded-xl bg-[#101520] border border-[#232e42] p-3 sm:p-3.5 flex flex-col gap-2.5 min-w-0">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div class="flex items-center gap-2 min-w-0">
              <h2 class="text-xs font-semibold uppercase tracking-wider text-slate-200 truncate">Paste Any SRT Script</h2>
              <span class="hidden sm:inline-flex px-2 py-0.5 rounded-full text-[10px] font-mono bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 shrink-0">Auto-detect</span>
            </div>
            <div class="flex items-center gap-1.5 shrink-0">
              <label class="px-3 py-1.5 min-h-[36px] sm:min-h-0 rounded-md bg-[#161d2b] hover:bg-[#1e283a] text-xs text-slate-200 font-medium border border-[#232e42] transition whitespace-nowrap cursor-pointer flex items-center">
                Upload .SRT
                <input id="srtFileInput" type="file" accept=".srt,.txt" class="hidden" />
              </label>
              <button id="btnParse" type="button" class="px-3 py-1.5 min-h-[36px] sm:min-h-0 rounded-md bg-sky-600/25 hover:bg-sky-600/40 text-xs text-sky-200 font-medium border border-sky-500/40 transition whitespace-nowrap">Detect Speakers</button>
            </div>
          </div>
          <textarea id="srtInput" spellcheck="false"
            class="w-full h-56 sm:h-72 lg:h-80 bg-[#090c12] border border-[#232e42] rounded-lg p-3 font-mono font-deva text-xs leading-relaxed text-slate-200 focus:outline-none focus:border-sky-500 resize-y"></textarea>
          <div class="flex flex-wrap items-center justify-between gap-2">
            <label class="flex items-center gap-2 text-xs text-slate-300 cursor-pointer select-none min-h-[32px]">
              <input id="chkAutoFit" type="checkbox" checked class="w-4 h-4 rounded bg-[#090c12] border-[#232e42] accent-sky-500" />
              <span>Auto-fit clip duration to SRT slot</span>
            </label>
            <span id="summaryPill" class="text-[11px] font-mono text-sky-300">0 speakers · 0 cues</span>
          </div>
        </div>

        <div class="lg:col-span-7 rounded-xl bg-[#101520] border border-[#232e42] p-3 sm:p-3.5 flex flex-col gap-2.5 min-w-0">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <h2 class="text-xs font-semibold uppercase tracking-wider text-slate-200">Detected Speakers</h2>
            <div class="flex items-center gap-2">
              <button id="btnJumpGallery" type="button" class="text-[11px] text-sky-300 hover:underline whitespace-nowrap">Browse All 16 →</button>
              <span id="speakerCountPill" class="px-2 py-0.5 rounded-full text-[11px] font-mono bg-amber-500/15 text-amber-300 border border-amber-500/30 whitespace-nowrap">0 detected</span>
            </div>
          </div>
          <div id="speakerGrid" class="space-y-2.5 lg:max-h-[380px] lg:overflow-y-auto lg:pr-1"></div>
        </div>
      </div>

      <!-- Cue Sheet -->
      <div class="rounded-xl bg-[#101520] border border-[#232e42] overflow-hidden">
        <div class="px-3 sm:px-3.5 py-2.5 border-b border-[#232e42] flex items-center justify-between gap-2">
          <h2 class="text-xs font-semibold uppercase tracking-wider text-slate-200">Dialogue Cue Sheet</h2>
          <span id="cueCountBadge" class="text-[11px] font-mono text-slate-400">0 cues</span>
        </div>
        <div id="cueList" class="divide-y divide-[#232e42]/70"></div>
        <div id="cuePager" class="hidden px-3 py-2.5 border-t border-[#232e42] flex items-center justify-between gap-2 text-xs text-slate-400">
          <span id="cuePagerInfo"></span>
          <button id="btnLoadMoreCues" type="button" class="px-3 py-1.5 rounded-md bg-[#161d2b] hover:bg-[#1e283a] border border-[#232e42] text-sky-300 font-medium transition">Show 60 more</button>
        </div>
      </div>
    </section>

    <div id="statusLog" class="rounded-xl bg-[#0b0f17] border border-[#232e42] px-3.5 py-2.5 text-xs font-mono text-slate-400 break-words">Ready.</div>
  </main>

  <script>
    const PALETTE = ['#f59e0b', '#10b981', '#38bdf8', '#a78bfa', '#fb7185', '#2dd4bf', '#f97316', '#84cc16'];
    let voiceCatalog = {};
    let cues = [];
    let speakers = {};
    let parseTimer = null;
    let galleryFilter = 'all';
    let previewCache = {};
    let activeAudio = null;
    let activeVoiceId = null;
    let sequentialPlay = false;

    const log = (msg, ok = true) => {
      const el = document.getElementById('statusLog');
      el.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
      el.className = `rounded-xl bg-[#0b0f17] border border-[#232e42] px-3.5 py-2.5 text-xs font-mono break-words ${ok ? 'text-emerald-300' : 'text-rose-300'}`;
    };

    const msToSrt = (ms) => {
      ms = Math.max(0, Math.round(ms));
      const h = String(Math.floor(ms / 3600000)).padStart(2,'0');
      const m = String(Math.floor((ms % 3600000) / 60000)).padStart(2,'0');
      const s = String(Math.floor((ms % 60000) / 1000)).padStart(2,'0');
      const mil = String(ms % 1000).padStart(3,'0');
      return `${h}:${m}:${s},${mil}`;
    };

    const fmtSec = (sec) => {
      sec = Math.max(0, Math.round(sec));
      const h = Math.floor(sec / 3600);
      const m = String(Math.floor((sec % 3600) / 60)).padStart(2, '0');
      const s = String(sec % 60).padStart(2, '0');
      return h > 0 ? `${h}:${m}:${s}` : `${m}:${s}`;
    };

    let progressTick = null;
    let progressStartMs = 0;
    let progressTargetEndMs = null;
    let progressPct = 0;

    function startProgress(stage, totalLabel = '0 / 0', estSec = null) {
      clearInterval(progressTick);
      progressStartMs = Date.now();
      progressTargetEndMs = estSec != null ? progressStartMs + estSec * 1000 : null;
      progressPct = 0;
      const panel = document.getElementById('progressPanel');
      panel.classList.remove('hidden', 'border-emerald-500/40', 'border-rose-500/40');
      panel.classList.add('border-sky-500/40');
      document.getElementById('progressDot').className = 'w-2.5 h-2.5 rounded-full bg-sky-400 animate-pulse shrink-0';
      document.getElementById('progressBar').className = 'h-full rounded-full progress-bar-active transition-[width] duration-300 ease-out';
      document.getElementById('progressBar').style.width = '2%';
      document.getElementById('progressPercent').textContent = '0%';
      document.getElementById('progressPercent').className = 'px-2.5 py-0.5 rounded-full text-xs sm:text-sm font-mono font-bold bg-sky-500/20 text-sky-300 border border-sky-500/40';
      document.getElementById('progressStage').textContent = stage;
      document.getElementById('progressCount').textContent = totalLabel;
      document.getElementById('progressElapsed').textContent = 'Elapsed: 00:00';
      document.getElementById('progressEta').textContent = estSec != null ? `Remaining: ~${fmtSec(estSec)}` : 'Remaining: estimating...';
      document.getElementById('progressEta').className = 'font-semibold text-amber-300';

      progressTick = setInterval(() => {
        const elapsed = (Date.now() - progressStartMs) / 1000;
        document.getElementById('progressElapsed').textContent = `Elapsed: ${fmtSec(elapsed)}`;
        if (progressTargetEndMs != null) {
          const rem = Math.max(0, (progressTargetEndMs - Date.now()) / 1000);
          document.getElementById('progressEta').textContent = rem > 0.5 ? `Remaining: ~${fmtSec(rem)}` : (progressPct >= 90 ? 'Remaining: almost done...' : 'Remaining: processing cue...');
        }
      }, 250);
    }

    function updateProgress(pct, stage, countLabel, etaSec) {
      progressPct = Math.max(0, Math.min(100, Math.round(pct)));
      document.getElementById('progressBar').style.width = `${Math.max(2, progressPct)}%`;
      document.getElementById('progressPercent').textContent = `${progressPct}%`;
      if (stage) document.getElementById('progressStage').textContent = stage;
      if (countLabel) document.getElementById('progressCount').textContent = countLabel;
      if (etaSec != null && isFinite(etaSec)) {
        progressTargetEndMs = Date.now() + Math.max(0, etaSec) * 1000;
        document.getElementById('progressEta').textContent = etaSec > 0.5 ? `Remaining: ~${fmtSec(etaSec)}` : (progressPct >= 90 ? 'Remaining: almost done...' : 'Remaining: processing cue...');
      }
    }

    function finishProgress(ok, stage, countLabel = null) {
      clearInterval(progressTick);
      progressTick = null;
      const elapsed = (Date.now() - progressStartMs) / 1000;
      const panel = document.getElementById('progressPanel');
      panel.classList.remove('border-sky-500/40', 'border-emerald-500/40', 'border-rose-500/40');
      panel.classList.add(ok ? 'border-emerald-500/40' : 'border-rose-500/40');
      document.getElementById('progressDot').className = ok
        ? 'w-2.5 h-2.5 rounded-full bg-emerald-400 shrink-0'
        : 'w-2.5 h-2.5 rounded-full bg-rose-400 shrink-0';
      const bar = document.getElementById('progressBar');
      bar.className = ok
        ? 'h-full rounded-full bg-emerald-500 transition-[width] duration-300 ease-out'
        : 'h-full rounded-full bg-rose-500 transition-[width] duration-300 ease-out';
      bar.style.width = ok ? '100%' : `${Math.max(5, progressPct)}%`;
      document.getElementById('progressPercent').textContent = ok ? '100%' : `${progressPct}%`;
      document.getElementById('progressPercent').className = ok
        ? 'px-2.5 py-0.5 rounded-full text-xs sm:text-sm font-mono font-bold bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
        : 'px-2.5 py-0.5 rounded-full text-xs sm:text-sm font-mono font-bold bg-rose-500/20 text-rose-300 border border-rose-500/40';
      document.getElementById('progressStage').textContent = stage;
      if (countLabel) document.getElementById('progressCount').textContent = countLabel;
      document.getElementById('progressElapsed').textContent = `Elapsed: ${fmtSec(elapsed)}`;
      document.getElementById('progressEta').textContent = ok ? 'Remaining: 00:00 · Complete' : 'Stopped due to error';
      document.getElementById('progressEta').className = ok ? 'font-semibold text-emerald-300' : 'font-semibold text-rose-300';
    }

    function switchTab(tab) {
      const isGallery = tab === 'gallery';
      document.getElementById('viewStudio').classList.toggle('hidden', isGallery);
      document.getElementById('viewGallery').classList.toggle('hidden', !isGallery);
      document.getElementById('tabStudio').className = isGallery
        ? 'flex-1 sm:flex-none px-3 py-1.5 min-h-[36px] sm:min-h-0 rounded-md text-slate-300 hover:text-white text-xs font-semibold transition whitespace-nowrap'
        : 'flex-1 sm:flex-none px-3 py-1.5 min-h-[36px] sm:min-h-0 rounded-md bg-sky-600 text-white text-xs font-semibold transition whitespace-nowrap';
      document.getElementById('tabGallery').className = isGallery
        ? 'flex-1 sm:flex-none px-3 py-1.5 min-h-[36px] sm:min-h-0 rounded-md bg-sky-600 text-white text-xs font-semibold transition whitespace-nowrap'
        : 'flex-1 sm:flex-none px-3 py-1.5 min-h-[36px] sm:min-h-0 rounded-md text-slate-300 hover:text-white text-xs font-semibold transition whitespace-nowrap';
      if (isGallery) renderVoiceGallery();
    }

    function stopActivePreview() {
      sequentialPlay = false;
      if (activeAudio) {
        try { activeAudio.pause(); activeAudio.currentTime = 0; } catch (_) {}
        activeAudio = null;
      }
      activeVoiceId = null;
      document.querySelectorAll('[data-vcard]').forEach(c => c.classList.remove('voice-card-playing'));
      document.querySelectorAll('[data-gplay]').forEach(b => b.textContent = 'Preview');
    }

    function buildGroupedVoiceOptions(selectedId) {
      const groups = {};
      Object.entries(voiceCatalog).forEach(([id, info]) => {
        if (!groups[info.group]) groups[info.group] = [];
        groups[info.group].push([id, info.label]);
      });
      return Object.entries(groups).map(([gName, items]) =>
        `<optgroup label="${gName}">${items.map(([id, label]) =>
          `<option value="${id}" ${id === selectedId ? 'selected' : ''}>${label}</option>`).join('')}</optgroup>`
      ).join('');
    }

    function getFilteredVoiceEntries() {
      return Object.entries(voiceCatalog).filter(([id, v]) => {
        if (galleryFilter === 'all') return true;
        if (galleryFilter === 'M' || galleryFilter === 'F') return v.gender === galleryFilter;
        return v.engine === galleryFilter;
      });
    }

    function renderVoiceGallery() {
      const grid = document.getElementById('voiceGalleryGrid');
      const spNames = Object.keys(speakers);
      const spOpts = spNames.map(n => `<option value="${n}">${n}</option>`).join('');
      const entries = getFilteredVoiceEntries();

      grid.innerHTML = entries.map(([id, v]) => {
        const engineBadge = v.engine === 'edge'
          ? `<span class="px-1.5 py-0.5 rounded text-[10px] font-mono bg-sky-500/15 text-sky-300 border border-sky-500/30">Edge Neural</span>`
          : `<span class="px-1.5 py-0.5 rounded text-[10px] font-mono bg-amber-500/15 text-amber-300 border border-amber-500/30">Offline Piper</span>`;
        const genderBadge = v.gender === 'F'
          ? `<span class="px-1.5 py-0.5 rounded text-[10px] font-mono bg-rose-500/15 text-rose-300 border border-rose-500/30">Female</span>`
          : `<span class="px-1.5 py-0.5 rounded text-[10px] font-mono bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">Male</span>`;
        const isPlaying = activeVoiceId === id;
        return `
        <div data-vcard="${id}" class="rounded-xl bg-[#101520] border border-[#232e42] p-3.5 flex flex-col justify-between gap-3 transition min-w-0 ${isPlaying ? 'voice-card-playing' : ''}">
          <div class="space-y-1.5 min-w-0">
            <div class="text-sm font-semibold text-white leading-snug break-words">${v.label}</div>
            <div class="flex flex-wrap items-center gap-1.5">
              ${engineBadge} ${genderBadge}
              <span class="px-1.5 py-0.5 rounded text-[10px] font-mono bg-slate-700/40 text-slate-300 border border-slate-600/40">${v.tag || 'Preset'}</span>
            </div>
          </div>
          <div class="flex flex-wrap sm:flex-nowrap items-center gap-2">
            <button type="button" data-gplay="${id}" class="px-3 py-2 sm:py-1.5 min-h-[40px] sm:min-h-0 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold transition shrink-0">${isPlaying ? 'Playing...' : 'Preview'}</button>
            ${spNames.length ? `
              <select data-gsel="${id}" class="flex-1 min-w-[90px] bg-[#090c12] border border-[#232e42] rounded-lg px-2 py-2 sm:py-1.5 text-xs text-slate-200 focus:outline-none focus:border-sky-500">${spOpts}</select>
              <button type="button" data-gassign="${id}" class="px-2.5 py-2 sm:py-1.5 min-h-[40px] sm:min-h-0 rounded-lg bg-sky-600/25 hover:bg-sky-600/40 border border-sky-500/40 text-sky-200 text-xs font-semibold shrink-0 transition">Assign</button>
            ` : `<span class="text-[11px] text-slate-500">Parse SRT to assign</span>`}
          </div>
        </div>`;
      }).join('');

      grid.querySelectorAll('[data-gplay]').forEach(btn => {
        btn.addEventListener('click', () => playGalleryVoice(btn.dataset.gplay, btn));
      });
      grid.querySelectorAll('[data-gassign]').forEach(btn => {
        btn.addEventListener('click', () => {
          const vid = btn.dataset.gassign;
          const spName = grid.querySelector(`[data-gsel="${vid}"]`)?.value;
          if (spName && speakers[spName]) {
            speakers[spName].voice_id = vid;
            renderSpeakers();
            log(`Assigned "${voiceCatalog[vid].label}" to speaker ${spName}!`);
          }
        });
      });
    }

    async function playGalleryVoice(voiceId, btnEl, onDone = null) {
      const text = document.getElementById('gallerySampleText').value.trim() || 'नमस्ते, मैं आपकी कैसे मदद कर सकता हूँ?';
      const cacheKey = `${voiceId}::${text}`;
      if (activeAudio) { try { activeAudio.pause(); } catch (_) {} }
      document.querySelectorAll('[data-vcard]').forEach(c => c.classList.remove('voice-card-playing'));
      document.querySelectorAll('[data-gplay]').forEach(b => b.textContent = 'Preview');

      activeVoiceId = voiceId;
      const card = document.querySelector(`[data-vcard="${voiceId}"]`);
      if (card) card.classList.add('voice-card-playing');
      if (btnEl) { btnEl.disabled = true; btnEl.textContent = 'Loading...'; }

      try {
        let url = previewCache[cacheKey];
        if (!url) {
          log(`Synthesizing preview for ${voiceCatalog[voiceId]?.label || voiceId}...`);
          const resp = await fetch('/api/preview-voice', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ speaker_name: 'Preview', text, speaker: { voice_id: voiceId, speed: 1.0, pitch_shift: 0.0 } })
          });
          if (!resp.ok) throw new Error(await resp.text());
          url = URL.createObjectURL(await resp.blob());
          previewCache[cacheKey] = url;
        }
        if (btnEl) { btnEl.disabled = false; btnEl.textContent = 'Playing...'; }
        const audio = new Audio(url);
        activeAudio = audio;
        audio.onended = () => {
          if (activeVoiceId === voiceId) {
            if (card) card.classList.remove('voice-card-playing');
            if (btnEl) btnEl.textContent = 'Preview';
            activeVoiceId = null;
          }
          if (onDone) onDone();
        };
        await audio.play();
        log(`Playing: ${voiceCatalog[voiceId]?.label || voiceId}`);
      } catch (e) {
        if (btnEl) { btnEl.disabled = false; btnEl.textContent = 'Preview'; }
        log(`Preview failed: ${e.message}`, false);
        if (onDone) onDone();
      }
    }

    async function previewAllFiltered() {
      stopActivePreview();
      sequentialPlay = true;
      const ids = getFilteredVoiceEntries().map(([id]) => id);
      if (!ids.length) return;
      startProgress(`Auditioning voices...`, `0 / ${ids.length} voices`, ids.length * 4);
      let idx = 0;
      const next = () => {
        if (!sequentialPlay) {
          finishProgress(true, 'Voice preview stopped', `${idx} / ${ids.length} voices`);
          return;
        }
        if (idx >= ids.length) {
          sequentialPlay = false;
          finishProgress(true, 'All filtered voices previewed', `${ids.length} / ${ids.length} voices`);
          return;
        }
        const vid = ids[idx++];
        const pct = Math.round(((idx - 1) / ids.length) * 100);
        const eta = (ids.length - idx + 1) * 4;
        updateProgress(pct, `Previewing ${voiceCatalog[vid]?.label || vid}...`, `${idx} / ${ids.length} voices`, eta);
        playGalleryVoice(vid, document.querySelector(`[data-gplay="${vid}"]`), () => setTimeout(next, 280));
      };
      next();
    }

    function renderSpeakers() {
      const names = Object.keys(speakers);
      document.getElementById('speakerCountPill').textContent = `${names.length} speaker${names.length === 1 ? '' : 's'}`;
      document.getElementById('summaryPill').textContent = `${names.length} speakers · ${cues.length} cues`;
      const el = document.getElementById('speakerGrid');
      if (!names.length) {
        el.innerHTML = `<div class="p-6 text-center text-xs text-slate-400 border border-dashed border-[#232e42] rounded-lg">No speakers detected yet. Paste an SRT script on the left.</div>`;
        return;
      }
      const counts = {};
      cues.forEach(c => { counts[c.voice] = (counts[c.voice] || 0) + 1; });

      el.innerHTML = names.map((name, idx) => {
        const cfg = speakers[name];
        const color = PALETTE[idx % PALETTE.length];
        return `
        <div class="rounded-lg bg-[#161d2b] border border-[#232e42] p-3 space-y-2.5 min-w-0">
          <div class="flex flex-col sm:flex-row sm:items-center gap-2">
            <div class="flex items-center gap-2 min-w-0 sm:min-w-[125px] shrink-0">
              <span class="w-2.5 h-2.5 rounded-full shrink-0" style="background:${color}"></span>
              <span class="text-xs font-semibold text-white truncate">${name}</span>
              <span class="text-[10px] font-mono text-slate-400 bg-[#090c12] px-1.5 py-0.5 rounded border border-[#232e42] shrink-0">${counts[name] || 0}</span>
            </div>
            <div class="flex items-center gap-2 flex-1 min-w-0">
              <select data-sp="${name}" data-k="voice_id" class="flex-1 min-w-0 bg-[#090c12] border border-[#232e42] rounded-md px-2 py-2 sm:py-1.5 text-xs text-slate-100 focus:outline-none focus:border-sky-500">
                ${buildGroupedVoiceOptions(cfg.voice_id)}
              </select>
              <button type="button" data-preview-sp="${name}" class="px-3 py-2 sm:py-1.5 min-h-[40px] sm:min-h-0 rounded-md bg-emerald-600/20 hover:bg-emerald-600/35 border border-emerald-500/40 text-emerald-300 text-xs font-medium shrink-0 transition">Test</button>
            </div>
          </div>
          <div class="grid grid-cols-2 sm:grid-cols-4 gap-3 text-[11px] sm:text-[10px] text-slate-300 pt-0.5">
            <label class="flex flex-col gap-1.5"><span>Speed <b class="font-mono text-sky-300">${cfg.speed.toFixed(2)}x</b></span>
              <input type="range" min="0.7" max="1.4" step="0.05" value="${cfg.speed}" data-sp="${name}" data-k="speed" /></label>
            <label class="flex flex-col gap-1.5"><span>Pitch <b class="font-mono text-sky-300">${cfg.pitch_shift >= 0 ? '+' : ''}${cfg.pitch_shift.toFixed(1)} st</b></span>
              <input type="range" min="-3" max="3" step="0.2" value="${cfg.pitch_shift}" data-sp="${name}" data-k="pitch_shift" /></label>
            <label class="flex flex-col gap-1.5"><span>Gain <b class="font-mono text-sky-300">${Math.round(cfg.gain*100)}%</b></span>
              <input type="range" min="0.4" max="1.4" step="0.05" value="${cfg.gain}" data-sp="${name}" data-k="gain" /></label>
            <label class="flex flex-col gap-1.5"><span>Pan <b class="font-mono text-sky-300">${cfg.pan === 0 ? 'C' : (cfg.pan < 0 ? 'L' : 'R') + Math.round(Math.abs(cfg.pan)*100)}</b></span>
              <input type="range" min="-0.8" max="0.8" step="0.05" value="${cfg.pan}" data-sp="${name}" data-k="pan" /></label>
          </div>
        </div>`;
      }).join('');

      el.querySelectorAll('[data-sp]').forEach(inp => {
        inp.addEventListener('input', (e) => {
          const name = e.target.dataset.sp, k = e.target.dataset.k;
          speakers[name][k] = k === 'voice_id' ? e.target.value : parseFloat(e.target.value);
          if (k !== 'voice_id') {
            const labelEl = e.target.closest('label')?.querySelector('b');
            if (labelEl) {
              const v = speakers[name][k];
              if (k === 'speed') labelEl.textContent = `${v.toFixed(2)}x`;
              else if (k === 'pitch_shift') labelEl.textContent = `${v >= 0 ? '+' : ''}${v.toFixed(1)} st`;
              else if (k === 'gain') labelEl.textContent = `${Math.round(v*100)}%`;
              else if (k === 'pan') labelEl.textContent = v === 0 ? 'C' : (v < 0 ? 'L' : 'R') + Math.round(Math.abs(v)*100);
            }
          }
        });
      });

      el.querySelectorAll('[data-preview-sp]').forEach(btn => {
        btn.addEventListener('click', async () => {
          const name = btn.dataset.previewSp;
          const orig = btn.textContent;
          btn.disabled = true; btn.textContent = '...';
          try {
            const sampleLine = (cues.find(c => c.voice === name) || {}).text || `नमस्ते, मैं ${name} हूँ।`;
            const resp = await fetch('/api/preview-voice', {
              method: 'POST', headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ speaker_name: name, text: sampleLine, speaker: speakers[name] })
            });
            if (!resp.ok) throw new Error(await resp.text());
            new Audio(URL.createObjectURL(await resp.blob())).play();
            log(`Playing ${name} (${voiceCatalog[speakers[name].voice_id]?.label || speakers[name].voice_id}).`);
          } catch (e) {
            log(`Preview error: ${e.message}`, false);
          } finally {
            btn.disabled = false; btn.textContent = orig;
          }
        });
      });
    }

    let visibleCueLimit = 60;
    function renderCues() {
      document.getElementById('cueCountBadge').textContent = `${cues.length} cues`;
      const el = document.getElementById('cueList');
      const names = Object.keys(speakers);
      const shown = cues.slice(0, visibleCueLimit);
      const pager = document.getElementById('cuePager');
      if (pager) {
        pager.classList.toggle('hidden', cues.length <= shown.length);
        document.getElementById('cuePagerInfo').textContent = `Showing ${shown.length} of ${cues.length} cues`;
      }
      el.innerHTML = shown.map((c, idx) => {
        const color = PALETTE[Math.max(0, names.indexOf(c.voice)) % PALETTE.length];
        const slotSec = ((c.end_ms - c.start_ms) / 1000).toFixed(2);
        return `
          <div class="p-3 sm:p-3.5 flex flex-col lg:flex-row lg:items-center gap-2.5 min-w-0">
            <div class="flex flex-wrap items-center justify-between lg:justify-start gap-2 lg:w-52 shrink-0">
              <div class="font-mono text-[11px]">
                <div class="text-sky-300">${msToSrt(c.start_ms)} → ${msToSrt(c.end_ms)}</div>
                <div class="text-slate-400 mt-0.5">#${idx+1} · ${slotSec}s slot ${c.meta ? `· <span class="text-emerald-300">WAV ${(c.meta.duration_ms/1000).toFixed(2)}s</span>` : ''}</div>
              </div>
              <div class="flex lg:hidden items-center gap-1.5">
                <span class="w-2 h-2 rounded-full shrink-0" style="background:${color}"></span>
                <span class="text-xs font-semibold text-white">${c.voice}</span>
              </div>
            </div>
            <div class="hidden lg:flex items-center gap-1.5 w-28 shrink-0">
              <span class="w-2 h-2 rounded-full shrink-0" style="background:${color}"></span>
              <span class="text-xs font-semibold text-white truncate">${c.voice}</span>
            </div>
            <div class="flex-1 min-w-0 text-sm text-slate-100 font-deva leading-relaxed break-words">${c.text}</div>
            <div class="flex flex-col sm:flex-row items-stretch sm:items-center gap-2 w-full lg:w-auto shrink-0">
              ${c.audioUrl ? `<div class="sm:w-44"><audio controls src="${c.audioUrl}"></audio></div>` : ''}
              <button type="button" data-render-id="${c.id}" class="px-3 py-2 sm:py-1.5 min-h-[40px] sm:min-h-0 rounded-lg bg-sky-600/25 hover:bg-sky-600/40 border border-sky-500/40 text-sky-200 text-xs font-medium transition whitespace-nowrap">Generate</button>
            </div>
          </div>`;
      }).join('');

      el.querySelectorAll('[data-render-id]').forEach(btn => {
        btn.addEventListener('click', () => renderSingle(parseInt(btn.dataset.renderId, 10)));
      });
    }

    async function parseScript(silent = false) {
      const srt = document.getElementById('srtInput').value;
      const resp = await fetch('/api/parse', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ srt })
      });
      const data = await resp.json();
      cues = data.cues;
      const nextSp = {};
      Object.entries(data.speakers).forEach(([name, defaults]) => {
        nextSp[name] = speakers[name] ? speakers[name] : defaults;
      });
      speakers = nextSp;
      renderSpeakers();
      renderCues();
      if (!silent) log(`Detected ${Object.keys(speakers).length} speaker(s) across ${cues.length} cue(s).`);
    }

    async function renderSingle(id) {
      const cue = cues.find(c => c.id === id);
      if (!cue) return;
      log(`Generating cue #${id} (${cue.voice})...`);
      const resp = await fetch('/api/render-cue', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cue, speaker: speakers[cue.voice] || {}, auto_fit: document.getElementById('chkAutoFit').checked })
      });
      if (!resp.ok) { log(`Error: ${await resp.text()}`, false); return; }
      const res = await resp.json();
      cue.meta = res;
      cue.audioUrl = `/api/cue-audio/${id}?t=${Date.now()}`;
      renderCues();
      log(`Cue #${id} ready (${res.duration_ms}ms, engine=${res.engine}) in ${res.gen_time_sec}s.`);
    }

    const ACTIVE_JOB_KEY = 'dv_active_job_id';
    let activeJobId = null;
    let jobPollTimer = null;

    function stopJobPolling() {
      if (jobPollTimer) { clearInterval(jobPollTimer); jobPollTimer = null; }
      const cancelBtn = document.getElementById('btnCancelJob');
      if (cancelBtn) cancelBtn.classList.add('hidden');
      const bgNote = document.getElementById('progressBgNote');
      if (bgNote) bgNote.classList.add('hidden');
    }

    async function pollJobStatus(jobId) {
      if (!jobId) return;
      try {
        const resp = await fetch(`/api/jobs/${encodeURIComponent(jobId)}?t=${Date.now()}`, { cache: 'no-store' });
        if (!resp.ok) {
          stopJobPolling();
          localStorage.removeItem(ACTIVE_JOB_KEY);
          return;
        }
        const st = await resp.json();
        const btn = document.getElementById('btnRenderAll');
        const cancelBtn = document.getElementById('btnCancelJob');
        const bgNote = document.getElementById('progressBgNote');

        if (st.status === 'running' || st.status === 'mixing' || st.status === 'queued') {
          activeJobId = jobId;
          btn.disabled = true;
          btn.textContent = `${st.percent}%`;
          if (cancelBtn) cancelBtn.classList.remove('hidden');
          if (bgNote) bgNote.classList.remove('hidden');
          const panel = document.getElementById('progressPanel');
          if (panel.classList.contains('hidden')) {
            startProgress(st.stage || 'Resuming background render...', `${st.completed || 0} / ${st.total || 0} cues`, st.eta_sec);
          }
          progressStartMs = Date.now() - (st.elapsed_sec || 0) * 1000;
          const staleSec = st.updated_at ? (Date.now() / 1000 - st.updated_at) : 0;
          const stageMsg = staleSec > 35
            ? `${st.stage} (slow response — ${Math.round(staleSec)}s, fallback active)`
            : st.stage;
          updateProgress(st.percent, stageMsg, `${st.completed || 0} / ${st.total || 0} cues`, st.eta_sec);
        } else if (st.status === 'completed') {
          stopJobPolling();
          activeJobId = null;
          btn.disabled = false;
          btn.textContent = 'Render All';
          const dlUrl = `/api/jobs/${encodeURIComponent(jobId)}/download`;
          document.getElementById('masterAudio').src = `${dlUrl}?t=${Date.now()}`;
          document.getElementById('btnDownload').href = dlUrl;
          if (st.master) {
            document.getElementById('masterMeta').textContent = `Master WAV ready: ${fmtSec(st.master.duration_ms / 1000)} · ${st.master.sample_rate} Hz Stereo (${st.master.cues_mixed} cues)`;
          }
          finishProgress(true, st.stage || 'Master Stereo WAV ready!', `${st.completed || st.total} / ${st.total} cues`);
          log(`Master WAV ready (${fmtSec(st.elapsed_sec || 0)})! Press Play or Download WAV.`);
        } else if (st.status === 'cancelled') {
          stopJobPolling();
          activeJobId = null;
          btn.disabled = false;
          btn.textContent = 'Render All';
          finishProgress(false, st.stage || 'Render cancelled', `${st.completed || 0} / ${st.total || 0} cues`);
          log(st.stage || 'Render cancelled.', false);
        } else if (st.status === 'failed') {
          stopJobPolling();
          activeJobId = null;
          btn.disabled = false;
          btn.textContent = 'Render All';
          finishProgress(false, st.stage || 'Render failed', `${st.completed || 0} / ${st.total || 0} cues`);
          log(`Render failed: ${st.error || 'Unknown error'}`, false);
        }
      } catch (_) {}
    }

    function beginJobPolling(jobId) {
      stopJobPolling();
      activeJobId = jobId;
      localStorage.setItem(ACTIVE_JOB_KEY, jobId);
      pollJobStatus(jobId);
      jobPollTimer = setInterval(() => pollJobStatus(jobId), 1500);
    }

    async function cancelActiveJob() {
      if (!activeJobId) return;
      try {
        await fetch(`/api/jobs/${encodeURIComponent(activeJobId)}/cancel`, { method: 'POST' });
        log('Cancelling background job...');
      } catch (_) {}
    }

    async function renderAll() {
      const btn = document.getElementById('btnRenderAll');
      const srtText = document.getElementById('srtInput').value;
      const totalEst = Math.max(1, cues.length);
      btn.disabled = true;
      btn.textContent = 'Starting...';
      startProgress(`Starting background render (${totalEst} cues)...`, `0 / ${totalEst} cues`, totalEst * 2.6 + 3);
      document.getElementById('progressBgNote').classList.remove('hidden');
      try {
        const resp = await fetch('/api/jobs/start', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ srt: srtText, speakers, auto_fit: document.getElementById('chkAutoFit').checked })
        });
        if (!resp.ok) throw new Error(await resp.text());
        const data = await resp.json();
        log(`Background job started (${data.total} cues). Safe to switch or close this tab!`);
        beginJobPolling(data.job_id);
      } catch (e) {
        finishProgress(false, `Failed to start: ${e.message}`);
        log(`Render failed: ${e.message}`, false);
        btn.disabled = false;
        btn.textContent = 'Render All';
      }
    }

    async function restoreLatestJob() {
      const saved = localStorage.getItem(ACTIVE_JOB_KEY);
      if (saved) {
        await pollJobStatus(saved);
        try {
          const r = await fetch(`/api/jobs/${encodeURIComponent(saved)}?t=${Date.now()}`, { cache: 'no-store' });
          if (r.ok) {
            const st = await r.json();
            if (st.status === 'running' || st.status === 'mixing' || st.status === 'queued') {
              beginJobPolling(saved);
            }
            return;
          }
        } catch (_) {}
      }
      try {
        const r = await fetch(`/api/jobs/latest?t=${Date.now()}`, { cache: 'no-store' });
        if (!r.ok) return;
        const st = await r.json();
        if (st && st.job_id) {
          localStorage.setItem(ACTIVE_JOB_KEY, st.job_id);
          if (st.status === 'running' || st.status === 'mixing' || st.status === 'queued') {
            beginJobPolling(st.job_id);
          } else if (st.status === 'completed') {
            await pollJobStatus(st.job_id);
          }
        }
      } catch (_) {}
    }

    async function init() {
      const resp = await fetch('/api/bootstrap');
      const data = await resp.json();
      voiceCatalog = data.voice_catalog;
      const total = Object.keys(voiceCatalog).length;
      document.getElementById('tabGallery').textContent = `Voices (${total})`;
      document.getElementById('btnJumpGallery').textContent = `Browse All ${total} →`;
      document.getElementById('srtInput').value = data.sample_srt;
      document.getElementById('backendStatus').textContent = `${total} Natural Zero-Key Voices · ${data.sample_rate}Hz`;
      await parseScript(true);
      await restoreLatestJob();
    }

    document.getElementById('tabStudio').addEventListener('click', () => switchTab('studio'));
    document.getElementById('tabGallery').addEventListener('click', () => switchTab('gallery'));
    document.getElementById('btnJumpGallery').addEventListener('click', () => switchTab('gallery'));
    document.getElementById('btnPreviewAll').addEventListener('click', previewAllFiltered);
    document.getElementById('btnStopPreview').addEventListener('click', stopActivePreview);
    document.getElementById('galleryFilters').querySelectorAll('.filter-chip').forEach(btn => {
      btn.addEventListener('click', () => {
        galleryFilter = btn.dataset.filter;
        document.querySelectorAll('.filter-chip').forEach(b => {
          b.className = b.dataset.filter === galleryFilter
            ? 'filter-chip px-3 py-2 sm:py-1.5 rounded-lg text-xs font-medium bg-sky-600 text-white whitespace-nowrap shrink-0'
            : 'filter-chip px-3 py-2 sm:py-1.5 rounded-lg text-xs font-medium bg-[#161d2b] text-slate-300 border border-[#232e42] whitespace-nowrap shrink-0';
        });
        renderVoiceGallery();
      });
    });

    document.getElementById('srtInput').addEventListener('input', () => {
      clearTimeout(parseTimer);
      parseTimer = setTimeout(() => parseScript(true), 400);
    });
    document.getElementById('btnParse').addEventListener('click', () => parseScript(false));
    document.getElementById('btnRenderAll').addEventListener('click', renderAll);
    document.getElementById('btnCancelJob').addEventListener('click', cancelActiveJob);
    document.getElementById('btnLoadMoreCues').addEventListener('click', () => {
      visibleCueLimit += 60;
      renderCues();
    });
    document.getElementById('srtFileInput').addEventListener('change', async (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const text = await file.text();
      document.getElementById('srtInput').value = text;
      visibleCueLimit = 60;
      log(`Loaded "${file.name}" (${Math.round(file.size / 1024)} KB). Detecting speakers...`);
      await parseScript(false);
    });
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'visible' && activeJobId) {
        pollJobStatus(activeJobId);
      }
    });
    init();
  </script>
</body>
</html>
"""

# -------------------------------------------------------------------------
# 5. FastAPI Application Routes
# -------------------------------------------------------------------------
app = FastAPI(title="DialogVox Studio v3")

class ParseReq(BaseModel):
    srt: str

class PreviewReq(BaseModel):
    speaker_name: str
    text: str
    speaker: Dict[str, Any] = {}

class CueReq(BaseModel):
    cue: Dict[str, Any]
    speaker: Dict[str, Any] = {}
    auto_fit: bool = True

class RenderAllReq(BaseModel):
    srt: str
    speakers: Dict[str, Any] = {}
    auto_fit: bool = True

@app.get("/healthz")
def healthz():
    return {"ok": True}

@app.get("/", response_class=HTMLResponse)
def index():
    return FRONTEND_HTML

@app.get("/api/bootstrap")
def bootstrap():
    return {
        "sample_rate": SAMPLE_RATE,
        "voice_catalog": VOICE_CATALOG,
        "sample_srt": USER_SAMPLE_SRT,
    }

@app.post("/api/parse")
def api_parse(req: ParseReq):
    cues = parse_srt_dialog(req.srt)
    unique = list(dict.fromkeys(c["voice"] for c in cues))
    sp_map = {}
    for idx, name in enumerate(unique):
        preset = DEFAULT_SPEAKER_PRESETS.get(name, {})
        sp_map[name] = {
            "voice_id": preset.get("voice_id", auto_assign_voice_id(name, idx)),
            "speed": float(preset.get("speed", 1.0)),
            "pitch_shift": float(preset.get("pitch_shift", 0.0)),
            "pan": float(preset.get("pan", [-0.25, 0.0, 0.25, -0.45, 0.45][idx % 5])),
            "gain": float(preset.get("gain", 1.0)),
        }
    return {"cues": cues, "speakers": sp_map}

@app.post("/api/preview-voice")
def api_preview_voice(req: PreviewReq):
    sp = req.speaker
    vid = str(sp.get("voice_id", "edge_madhur_natural"))
    safe_id = re.sub(r"[^a-zA-Z0-9_]+", "_", vid)
    preview_path = os.path.join(PREVIEWS_DIR, f"preview_{safe_id}.wav")
    synthesize_cue(
        cue_id=0,
        text=req.text,
        speaker_name=req.speaker_name,
        voice_id=vid,
        speed=float(sp.get("speed", 1.0)),
        pitch_shift=float(sp.get("pitch_shift", 0.0)),
        slot_ms=0,
        auto_fit=False,
        out_path=preview_path,
    )
    return FileResponse(preview_path, media_type="audio/wav", filename=f"preview_{safe_id}.wav")

@app.post("/api/render-cue")
def api_render_cue(req: CueReq):
    c, sp = req.cue, req.speaker
    slot_ms = max(250, int(c["end_ms"]) - int(c["start_ms"]))
    return synthesize_cue(
        cue_id=int(c["id"]),
        text=str(c["text"]),
        speaker_name=str(c["voice"]),
        voice_id=str(sp.get("voice_id", "")),
        speed=float(sp.get("speed", 1.0)),
        pitch_shift=float(sp.get("pitch_shift", 0.0)),
        slot_ms=slot_ms,
        auto_fit=req.auto_fit,
    )

@app.post("/api/render-all")
def api_render_all(req: RenderAllReq):
    cues = parse_srt_dialog(req.srt)
    if not cues:
        raise HTTPException(status_code=400, detail="No valid SRT cues found.")
    for c in cues:
        sp = req.speakers.get(c["voice"], {})
        slot_ms = max(250, c["end_ms"] - c["start_ms"])
        c["meta"] = synthesize_cue(
            cue_id=c["id"],
            text=c["text"],
            speaker_name=c["voice"],
            voice_id=str(sp.get("voice_id", "")),
            speed=float(sp.get("speed", 1.0)),
            pitch_shift=float(sp.get("pitch_shift", 0.0)),
            slot_ms=slot_ms,
            auto_fit=req.auto_fit,
        )
    master = mix_master_wav(cues, speaker_cfg=req.speakers)
    return {"cues": cues, "master": master}

@app.post("/api/render-all-stream")
def api_render_all_stream(req: RenderAllReq):
    cues = parse_srt_dialog(req.srt)
    if not cues:
        raise HTTPException(status_code=400, detail="No valid SRT cues found.")

    def gen():
        t_start = time.time()
        total = len(cues)
        est_per_cue = 3.0
        yield json.dumps({
            "type": "start",
            "total": total,
            "percent": 2,
            "elapsed_sec": 0.0,
            "eta_sec": round(total * est_per_cue + 2.0, 1),
        }) + "\n"

        durations = []
        try:
            for idx, c in enumerate(cues, start=1):
                elapsed = time.time() - t_start
                avg = (sum(durations) / len(durations)) if durations else est_per_cue
                eta_before = (total - idx + 1) * avg + 2.0
                pct_start = int(((idx - 1) / total) * 90)
                yield json.dumps({
                    "type": "cue_start",
                    "index": idx,
                    "total": total,
                    "voice": c["voice"],
                    "percent": max(2, pct_start),
                    "elapsed_sec": round(elapsed, 2),
                    "eta_sec": round(eta_before, 1),
                }) + "\n"

                c_t0 = time.time()
                sp = req.speakers.get(c["voice"], {})
                slot_ms = max(250, c["end_ms"] - c["start_ms"])
                c["meta"] = synthesize_cue(
                    cue_id=c["id"],
                    text=c["text"],
                    speaker_name=c["voice"],
                    voice_id=str(sp.get("voice_id", "")),
                    speed=float(sp.get("speed", 1.0)),
                    pitch_shift=float(sp.get("pitch_shift", 0.0)),
                    slot_ms=slot_ms,
                    auto_fit=req.auto_fit,
                )
                durations.append(max(0.2, time.time() - c_t0))
                avg = sum(durations) / len(durations)
                eta_after = (total - idx) * avg + 2.0
                pct_done = int((idx / total) * 90)
                yield json.dumps({
                    "type": "cue_done",
                    "index": idx,
                    "total": total,
                    "cue": c,
                    "percent": pct_done,
                    "elapsed_sec": round(time.time() - t_start, 2),
                    "eta_sec": round(eta_after, 1),
                }) + "\n"

            yield json.dumps({
                "type": "mixing",
                "total": total,
                "percent": 94,
                "elapsed_sec": round(time.time() - t_start, 2),
                "eta_sec": 2.0,
            }) + "\n"

            master = mix_master_wav(cues, speaker_cfg=req.speakers)
            yield json.dumps({
                "type": "done",
                "percent": 100,
                "cues": cues,
                "master": master,
                "elapsed_sec": round(time.time() - t_start, 2),
                "eta_sec": 0.0,
            }) + "\n"
        except Exception as e:
            yield json.dumps({
                "type": "error",
                "detail": str(e),
            }) + "\n"

    return StreamingResponse(
        gen(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

@app.get("/api/cue-audio/{cue_id}")
def api_cue_audio(cue_id: int):
    path = os.path.join(CUES_DIR, f"cue_{cue_id}.wav")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Cue audio not rendered yet.")
    return FileResponse(path, media_type="audio/wav", filename=f"cue_{cue_id}.wav")

@app.get("/api/download-master")
def api_download_master():
    if not os.path.exists(MASTER_WAV_PATH):
        raise HTTPException(status_code=404, detail="Master WAV not rendered yet.")
    return FileResponse(MASTER_WAV_PATH, media_type="audio/wav", filename="dialogvox_master.wav")

@app.post("/api/jobs/start")
def api_job_start(req: RenderAllReq):
    cues = parse_srt_dialog(req.srt)
    if not cues:
        raise HTTPException(status_code=400, detail="No valid SRT cues found.")
    job_id = uuid.uuid4().hex[:12]
    _cleanup_old_jobs(keep_job_id=job_id)
    cancel_evt = threading.Event()
    with _JOBS_LOCK:
        _JOB_CANCEL_EVENTS[job_id] = cancel_evt
    _write_job_state(job_id, {
        "job_id": job_id,
        "status": "queued",
        "percent": 0,
        "total": len(cues),
        "completed": 0,
        "stage": f"Queued {len(cues)} cues for background render...",
        "elapsed_sec": 0.0,
        "eta_sec": round(len(cues) * 2.6 + 3.0, 1),
        "master_ready": False,
        "master": None,
        "error": None,
    })
    t = threading.Thread(
        target=_run_background_job,
        args=(job_id, cues, req.speakers, req.auto_fit),
        daemon=True,
    )
    t.start()
    return {"job_id": job_id, "total": len(cues), "status": "queued"}

@app.get("/api/jobs/latest")
def api_job_latest():
    if not os.path.exists(_LATEST_JOB_FILE):
        return {}
    try:
        with open(_LATEST_JOB_FILE, "r", encoding="utf-8") as f:
            info = json.load(f)
        st = _read_job_state(info.get("job_id", ""))
        return st or {}
    except Exception:
        return {}

@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str):
    st = _read_job_state(job_id)
    if not st:
        raise HTTPException(status_code=404, detail="Job not found.")
    return st

@app.post("/api/jobs/{job_id}/cancel")
def api_job_cancel(job_id: str):
    with _JOBS_LOCK:
        evt = _JOB_CANCEL_EVENTS.get(job_id)
    if evt:
        evt.set()
        return {"ok": True, "status": "cancelling"}
    st = _read_job_state(job_id)
    if not st:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {"ok": True, "status": st.get("status")}

@app.get("/api/jobs/{job_id}/download")
def api_job_download(job_id: str):
    p = os.path.join(_job_dir(job_id), "master.wav")
    if not os.path.exists(p):
        raise HTTPException(status_code=404, detail="Master WAV not ready yet.")
    return FileResponse(p, media_type="audio/wav", filename=f"dialogvox_{job_id}.wav")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "10000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
```
