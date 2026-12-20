#!/usr/bin/env python3
"""Skydive clone lokal — bicara/lisan atau teks -> Qwen mikir -> eksekusi di desktop.

Alur: rekam mic (atau teks) -> whisper STT -> screenshot -> model vision (Qwen/Nemotron-VL)
-> loop aksi JSON (click/type/key/scroll/wait/done) via xdotool -> notifikasi hasil.
"""
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import urllib.error

HOME = os.path.expanduser("~")
BASE = os.path.join(HOME, ".local/share/skydive")
LOG = os.path.join(BASE, "log.txt")
FRAME = "/tmp/skydive_frame.jpg"
WAV = "/tmp/skydive_cmd.wav"

NIM_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
BRAIN_MODEL = "qwen/qwen4-35b-a3b"          # requested by user
EYES_FALLBACK = "nvidia/nemotron-3.5-super-vl-120b-a12b"
LOCAL_URL = "http://127.0.0.1:8099/v1/chat/completions"
LOCAL_MODEL = "local-vlm"
LLAMA_BIN = os.path.join(BASE, "llama/llama-server")
VLM_MODEL = os.path.join(HOME, "models/vlm/vlm.gguf")
VLM_MMPROJ = os.path.join(HOME, "models/vlm/mmproj.gguf")
MAX_STEPS = 6
REC_SECONDS = 7

SYSTEM_PROMPT = """Kamu adalah agen computer-use (mirip Skydive). Kamu melihat screenshot desktop user dan mendapat satu perintah suara/teks dalam bahasa Indonesia.

Tugasmu: eksekusi perintah dengan SERI aksi kecil. Setiap balasan HARUS berupa SATU objek JSON saja (tanpa markdown, tanpa teks lain):
{"action":"click","x":<pixel_x>,"y":<pixel_y>}
{"action":"double_click","x":<pixel_x>,"y":<pixel_y>}
{"action":"type","text":"<teks>"}
{"action":"key","keys":"<kombinasi xdotool, misal ctrl+t atau return>"}
{"action":"scroll","direction":"down|up"}
{"action":"wait","seconds":1}
{"action":"done","message":"<ringkasan singkat apa yang sudah dilakukan, bahasa Indonesia>"}

Aturan:
- Koordinat x,y dalam PIXEL screenshot yang dikirim (ukuran tertulis di pesan).
- Klik elemen yang TEPAT terlihat di screenshot.
- Satu balasan = satu aksi. Setelah eksekusi kamu akan dapat frame baru + hasil aksi sebelumnya.
- Jika tugas selesai atau tidak mungkin, balas done.
- Jangan pernah mengarang koordinat di luar layar.
"""


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    try:
        with open(LOG, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass
    print(line, file=sys.stderr)


def nim_key():
    try:
        with open(os.path.join(HOME, ".hermes/.env")) as f:
            for line in f:
                if line.startswith("NVIDIA_API_KEY="):
                    return line.split("=", 1)[1].strip()
    except Exception:
        pass
    return os.environ.get("NVIDIA_API_KEY", "")


def notify(title, body):
    # notify-send rusak di sistem ini (libnotify mismatch) -> pakai zenity
    try:
        subprocess.run(["zenity", "--notification", "--text", f"{title} — {body}"], timeout=10)
    except Exception:
        pass


def record_audio():
    notify("🎤 Skydive", "Bicara sekarang... (7 detik)")
    log("merekam mic...")
    try:
        subprocess.run(
            ["arecord", "-q", "-f", "S16_LE", "-r", "16000", "-c", "1",
             "-d", str(REC_SECONDS), WAV],
            timeout=REC_SECONDS + 5, check=True,
        )
        return True
    except Exception as e:
        log(f"mic gagal: {e}")
        return False


def transcribe():
    notify("🎧 Skydive", "Memproses suara...")
    # Baca WAV manual (wave+numpy) supaya tidak bergantung pada PyAV yang bermasalah
    import wave
    import numpy as np
    from faster_whisper import WhisperModel
    with wave.open(WAV, "rb") as w:
        raw = w.readframes(w.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    peak = float(np.abs(audio).max())
    if peak > 0:
        audio = audio * min(0.9 / peak, 30.0)  # normalisasi biar whisper dengar
    model = WhisperModel("base", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(audio, language="id")
    text = " ".join(s.text.strip() for s in segments).strip()
    log(f"suara -> teks: {text!r}")
    return text


def screenshot():
    subprocess.run(["scrot", "-z", "-o", FRAME.replace(".jpg", ".png")], timeout=15)
    png = FRAME.replace(".jpg", ".png")
    # kompres ke jpeg biar ringan
    from PIL import Image
    Image.open(png).convert("RGB").save(FRAME, "JPEG", quality=70)
    os.remove(png)
    with open(FRAME, "rb") as f:
        return base64.b64encode(f.read()).decode(), (1366, 768)


def local_server_ready():
    try:
        urllib.request.urlopen("http://127.0.0.1:8099/health", timeout=2)
        return True
    except Exception:
        return False


def ensure_local_server():
    """Nyalakan llama-server lokal (fallback vision) kalau belum jalan."""
    if local_server_ready():
        return True
    if not os.path.exists(VLM_MODEL) or not os.path.exists(LLAMA_BIN):
        return False
    log("menyalakan llama-server lokal (VLM 3B)...")
    args = [LLAMA_BIN, "-m", VLM_MODEL, "--port", "8099", "-c", "4096",
            "--host", "127.0.0.1", "-ngl", "0", "--no-webui"]
    if os.path.exists(VLM_MMPROJ):
        args += ["--mmproj", VLM_MMPROJ]
    proc = subprocess.Popen(args, stdout=open("/tmp/llama-server.log", "w"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    for i in range(90):
        time.sleep(2)
        if local_server_ready():
            log("llama-server lokal SIAP")
            return True
        if proc.poll() is not None:
            log("llama-server mati saat start -> jangan tunggu")
            return False
    return False


def call_model(provider, b64, w, h, task, history):
    body = {
        "model": provider["model"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": f"Ukuran layar: {w}x{h} pixel. Perintah: {task}"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
            ]},
        ] + history,
        "max_tokens": 600,
        "temperature": 0.2,
    }
    headers = {"Content-Type": "application/json"}
    if provider.get("key"):
        headers["Authorization"] = "Bearer " + provider["key"]
    req = urllib.request.Request(
        provider["url"], data=json.dumps(body).encode(), headers=headers,
    )
    r = json.load(urllib.request.urlopen(req, timeout=120))
    msg = r["choices"][0]["message"]
    return (msg.get("content") or "").strip()


def parse_action(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def execute(act):
    a = act.get("action")
    try:
        if a == "click":
            subprocess.run(["xdotool", "mousemove", str(int(act["x"])), str(int(act["y"])),
                            "click", "1"], timeout=10)
            return "klik"
        if a == "double_click":
            subprocess.run(["xdotool", "mousemove", str(int(act["x"])), str(int(act["y"])),
                            "click", "--repeat", "2", "--delay", "120", "1"], timeout=10)
            return "klik ganda"
        if a == "type":
            subprocess.run(["xdotool", "type", "--delay", "15", str(act["text"])], timeout=15)
            return f"ketik: {act['text'][:40]}"
        if a == "key":
            subprocess.run(["xdotool", "key", str(act["keys"])], timeout=10)
            return f"key: {act['keys']}"
        if a == "scroll":
            btn = "5" if act.get("direction") == "up" else "4"
            subprocess.run(["xdotool", "click", btn, btn, btn], timeout=10)
            return "scroll"
        if a == "wait":
            time.sleep(min(float(act.get("seconds", 1)), 5))
            return "tunggu"
    except Exception as e:
        return f"error eksekusi: {e}"
    return None


def run(task):
    log(f"tugas: {task!r}")
    notify("🪂 Skydive", f"Mengerjakan: {task[:60]}")
    b64, (w, h) = screenshot()
    history = []
    last_result = ""
    providers = [
        {"name": "nim-qwen", "url": NIM_URL, "model": BRAIN_MODEL, "key": nim_key()},
        {"name": "nim-vl", "url": NIM_URL, "model": EYES_FALLBACK, "key": nim_key()},
        {"name": "local-vlm", "url": LOCAL_URL, "model": LOCAL_MODEL, "key": ""},
    ]
    for step in range(MAX_STEPS):
        act = None
        for attempt in range(2):
            for prov in providers:
                if prov["name"] == "local-vlm" and not ensure_local_server():
                    continue
                try:
                    raw = call_model(prov, b64, w, h, task, history + [
                        {"role": "assistant", "content": "state sebelumnya: " + (last_result or "mulai")},
                        {"role": "user", "content": f"Hasil aksi sebelumnya: {last_result or 'belum ada'}. Lanjut. Balas JSON saja."},
                    ])
                    act = parse_action(raw)
                    if act:
                        log(f"step {step+1} provider={prov['name']} aksi={act}")
                        break
                except urllib.error.HTTPError as e:
                    log(f"{prov['name']} attempt {attempt+1}: HTTP {e.code}")
                except Exception as e:
                    log(f"{prov['name']} attempt {attempt+1}: {str(e)[:100]}")
                time.sleep(2)
            if act:
                break
        if not act:
            notify("⚠️ Skydive",
                   f"Perintah '{task[:50]}' DITERIMA ✅ tapi model vision belum siap "
                   f"(NIM down & VLM lokal masih di-download). Coba lagi sebentar.")
            return False
        hist_entry = act
        res = execute(act)
        last_result = res or "tidak dikenal"
        history.append({"role": "assistant", "content": json.dumps(hist_entry)})
        if act.get("action") == "done":
            msg = act.get("message", "selesai")
            notify("✅ Skydive", msg)
            log(f"selesai: {msg}")
            return msg
        time.sleep(1.0)
        b64, (w, h) = screenshot()
    notify("⏹️ Skydive", f"Berkhenti setelah {MAX_STEPS} langkah. Terakhir: {last_result}")
    return f"Berkhenti setelah {MAX_STEPS} langkah. Terakhir: {last_result}"


def speak(text):
    """Bicara keluar: edge-tts (suara Indonesia) lalu fallback spd-say."""
    if not text:
        return
    try:
        import asyncio
        import edge_tts
        mp3 = "/tmp/skydive_say.mp3"
        asyncio.run(edge_tts.Communicate(text, "id-ID-GadisNeural").save(mp3))
        subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", mp3],
                       timeout=45)
        return
    except Exception as e:
        log("edge-tts gagal: " + str(e)[:80])
    try:
        subprocess.run(["spd-say", "-l", "id", text], timeout=30)
    except Exception:
        pass


def set_live_icon(on):
    """Ganti icon.png di desktop: hijau (nyala) atau abu (mati)."""
    src = os.path.join(BASE, "icon_live.png" if on else "icon_off.png")
    dst = os.path.join(BASE, "icon.png")
    try:
        import shutil
        shutil.copy(src, dst)
    except Exception as e:
        log("ganti icon gagal: " + str(e)[:80])


def live_loop():
    """Mode live: dengar mic terus-menerus; begitu user bicara -> transkrip -> eksekusi."""
    import wave
    import numpy as np
    set_live_icon(True)
    notify("🪂 Skydive LIVE", "Mendengar... bicaralah kapan saja.")
    log("live: mulai mendengar")
    proc = subprocess.Popen(
        ["arecord", "-q", "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "raw"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    CHUNK = 8000  # 0.5 detik
    ONSET_RMS = 3200
    OFF_RMS = 1100
    OFF_AFTER = 6   # 6 chunk hening = 3 detik
    MAX_REC = 24    # 12 detik maksimum
    recording = []
    silence = 0
    rec_chunks = 0
    from faster_whisper import WhisperModel
    model = None
    while True:
        raw = proc.stdout.read(CHUNK * 2)
        if len(raw) < CHUNK * 2:
            break
        a = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
        rms = float(np.sqrt((a ** 2).mean()))
        if not recording:
            if rms > ONSET_RMS:
                recording = [a]
                rec_chunks = 1
                silence = 0
                notify("🎤 Skydive", "Mendengar perintah...")
        else:
            recording.append(a)
            rec_chunks += 1
            if rms < OFF_RMS:
                silence += 1
            else:
                silence = 0
            if silence >= OFF_AFTER or rec_chunks >= MAX_REC:
                audio = np.concatenate(recording)
                recording = []
                silence = 0
                peak = float(np.abs(audio).max())
                if peak > 0:
                    audio = (audio * min(0.9 / peak, 30.0)).astype(np.float32)
                if model is None:
                    model = WhisperModel("base", device="cpu", compute_type="int8")
                segments, _ = model.transcribe(audio, language="id")
                text = " ".join(s.text.strip() for s in segments).strip()
                log(f"live: terdengar {text!r}")
                if text:
                    res = run(text)
                    speak(res if res else "Maaf, perintah diterima tapi model vision belum siap. Coba lagi sebentar.")
                    notify("🪂 Skydive LIVE", "Siaga lagi. Bicara kapan saja.")
    set_live_icon(False)


def show_error(e):
    import traceback
    tb = traceback.format_exc()
    try:
        with open(os.path.join(BASE, "crash.log"), "w") as f:
            f.write(tb)
    except Exception:
        pass
    log("CRASH: " + str(e)[:200])
    try:
        subprocess.run(["zenity", "--error", "--text",
                        f"Skydive error:\n{str(e)[:300]}"], timeout=30)
    except Exception:
        pass


def main():
    try:
        if "--live" in sys.argv:
            live_loop()
            return
        if len(sys.argv) > 1:
            task = " ".join(sys.argv[1:])
        else:
            if not record_audio():
                task = input("Perintah (teks): ").strip()
            else:
                task = transcribe()
        if not task:
            # suara tidak terdengar -> minta teks lewat dialog, jangan diam saja
            try:
                task = subprocess.run(
                    ["zenity", "--entry", "--title", "Skydive",
                     "--text", "Suara tidak terdengar. Ketik perintah:"],
                    capture_output=True, text=True, timeout=120).stdout.strip()
            except Exception:
                task = ""
        if not task:
            notify("🪂 Skydive", "Tidak ada perintah.")
            return
        run(task)
    except Exception as e:
        show_error(e)


if __name__ == "__main__":
    main()