"""Gentle generated background drone (tanpura-like Sa-Pa-Sa) - pure local synth."""
from __future__ import annotations
import math, struct, wave
from pathlib import Path


def make_drone(out: Path, seconds: float, base_hz: float = 130.81) -> Path:
    sr = 44100
    n = int(sr * seconds)
    notes = [1.0, 1.5, 2.0, 1.5]  # Sa Pa Sa' Pa cycle
    frames = bytearray()
    cycle = 2.4  # seconds per pluck cycle
    for i in range(n):
        t = i / sr
        idx = int(t / (cycle / 4)) % 4
        local = (t % (cycle / 4)) / (cycle / 4)
        freq = base_hz * notes[idx]
        env = math.exp(-2.2 * local)
        fade = min(1.0, t / 1.5, max(0.0, (seconds - t) / 2.0))
        v = (math.sin(2 * math.pi * freq * t) * 0.55
             + math.sin(2 * math.pi * freq * 2 * t) * 0.18
             + math.sin(2 * math.pi * base_hz * t) * 0.22) * env * fade
        sample = int(max(-1.0, min(1.0, v)) * 9000)
        frames += struct.pack("<h", sample)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(bytes(frames))
    return out
