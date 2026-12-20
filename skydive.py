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
    from faster_whisper import WhisperModel
    model = WhisperModel("base", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(WAV, language="id")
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


def call_model(model, b64, w, h, task, history):
    body = {
        "model": model,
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
    req = urllib.request.Request(
        NIM_URL, data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + nim_key(),
                 "Content-Type": "application/json"},
    )
    r = json.load(urllib.request.urlopen(req, timeout=90))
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
    for step in range(MAX_STEPS):
        act = None
        raw = ""
        for attempt in range(3):
            for model in (BRAIN_MODEL, EYES_FALLBACK):
                try:
                    raw = call_model(model, b64, w, h, task, history + [
                        {"role": "assistant", "content": "state sebelumnya: " + (last_result or "mulai")},
                        {"role": "user", "content": f"Hasil aksi sebelumnya: {last_result or 'belum ada'}. Lanjut. Balas JSON saja."},
                    ])
                    act = parse_action(raw)
                    if act:
                        log(f"step {step+1} model={model} aksi={act}")
                        break
                except urllib.error.HTTPError as e:
                    log(f"model {model} attempt {attempt+1}: HTTP {e.code}")
                except Exception as e:
                    log(f"model {model} attempt {attempt+1}: {str(e)[:100]}")
                time.sleep(2)
            if act:
                break
        if not act:
            notify("⚠️ Skydive", "Model vision NIM sedang down (content safety). Coba lagi sebentar lagi.")
            return False
        hist_entry = act
        res = execute(act)
        last_result = res or "tidak dikenal"
        history.append({"role": "assistant", "content": json.dumps(hist_entry)})
        if act.get("action") == "done":
            msg = act.get("message", "selesai")
            notify("✅ Skydive", msg)
            log(f"selesai: {msg}")
            return True
        time.sleep(1.0)
        b64, (w, h) = screenshot()
    notify("⏹️ Skydive", f"Berkhenti setelah {MAX_STEPS} langkah. Terakhir: {last_result}")
    return False


def main():
    if len(sys.argv) > 1:
        task = " ".join(sys.argv[1:])
    else:
        if not record_audio():
            task = input("Perintah (teks): ").strip()
        else:
            task = transcribe()
    if not task:
        notify("🪂 Skydive", "Tidak ada perintah.")
        return
    run(task)


if __name__ == "__main__":
    main()