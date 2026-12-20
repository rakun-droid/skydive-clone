# 🪂 Skydive Clone — Voice Computer-Use Agent for Linux

An open-source, local-first take on voice-driven computer control, inspired by
[OpenAI Skydive](https://openai.com/index/meet-skydive/) (Dec 2026). Speak a
command, and an LLM watches your screen and clicks, types, and scrolls for you —
on **Linux X11**, with **no cloud subscription** required for the glue layer.

Built as a personal portfolio project on a **ThinkPad X240 (4-core CPU, 8 GB RAM, no GPU)**.

## How it works

```
🎤 voice command
   └─> faster-whisper (local STT, Indonesian)
        └─> screenshot (scrot) + command sent to a vision LLM via OpenAI-compatible API
             └─> model replies with ONE small JSON action
                  └─> core executes via xdotool (click / type / key / scroll / wait)
                       └─> new screenshot, repeat until "done" (max 6 steps)
                            └─> desktop notification with the result
```

Design choices that mirror Skydive's ideas, in miniature:

- **The model has no hands.** It only *proposes* a JSON action; the Python
  script is the executor. Nothing the model says touches the OS directly.
- **One action per turn.** After each action a fresh screenshot is captured, so
  stale clicks on moved windows fail fast instead of cascading.
- **Bounded loop.** Hard cap of 6 steps; the model must say `done`.
- **Auditable.** Every run is appended to `log.txt` with timestamps.

## Model chain (resilient by design)

1. `qwen/qwen4-35b-a3b` — primary brain (user preference)
2. `nvidia/nemotron-3.5-super-vl-120b-a12b` — fallback when the primary rejects images

Both are reached through the NVIDIA NIM OpenAI-compatible endpoint. The free
tier's content-safety service occasionally returns HTTP 503; the app retries
with backoff and notifies the user instead of crashing. Any OpenAI-compatible
vision endpoint can be substituted by editing two constants at the top of
`skydive.py`.

## Requirements

- Linux with X11 (tested on Linux Mint / Cinnamon)
- Python 3.12+, `arecord` (ALSA), `scrot`, `xdotool`, `notify-send`
- Python deps: `faster-whisper`, `pillow` (isolated in a venv)
- An NVIDIA NIM API key (or any OpenAI-compatible vision endpoint)

## Install

```bash
git clone https://github.com/<you>/skydive-clone && cd skydive-clone
python3.12 -m venv venv
./venv/bin/pip install faster-whisper pillow
cp Skydive.desktop ~/Desktop/   # gives you the desktop icon
```

Put your NIM key in `~/.hermes/.env` as `NVIDIA_API_KEY=...` (or edit `nim_key()`).

## Use

- **Click the 🪂 icon** on the desktop → speak within 7 seconds → watch it work.
- **Text mode** (no mic needed): `./run.sh "buka aplikasi calculator"`

## Example session

> 🎤 "buka calculator dan hitung 12*8"

The agent clicks the app launcher, types `calc`, opens the calculator, types
`12*8`, and reports: *"Membuka kalkulator dan menampilkan hasil 96."*

## Project status

Early / experimental. The action loop, STT, icon and launcher are working;
screen-understanding quality depends on the vision model behind the chain.
PRs and ideas welcome.

## References

- [Skydive (OpenAI)](https://openai.com/index/meet-skydive/) — referensi asli yang ditiru.
- YouTube: [10 NEW GitHub Repos You NEED to See! — AI Agents, Coding & Developer Tools](https://youtu.be/8DvwcZq2SU8) — referensi repo AI agent buat dicoba nantinya.
- YouTube: [Pakai Claude Code $0?! Akses 1,3 Miliar Token Gratis](https://youtu.be/EfRElAI4jck) — referensi token gratis buat AI coding (bukan langsung untuk Skydive, tapi relevan kalau mau lanjut pakai agent ini).

## License

MIT — see [LICENSE](LICENSE).