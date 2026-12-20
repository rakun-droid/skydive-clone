#!/bin/bash
# Launcher Skydive clone — set display & jalankan app
export DISPLAY=:0
export XAUTHORITY=/home/raihanid/.Xauthority
export HOME=/home/raihanid
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
exec /home/raihanid/.local/share/skydive/venv/bin/python /home/raihanid/.local/share/skydive/skydive.py "$@"