#!/usr/bin/env python3
"""
Generates seamless, royalty-free placeholder loops for the localized sound
categories (mono, 44.1 kHz, 16-bit WAV). Real field recordings can replace any
of them in Unity's LocalizedSoundLibrary asset without code changes.

  python3 Tools/LocalizedSound/synth_ambience.py <output folder>
"""
import os, sys
import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 44100
LEN = 16.0       # loop length (seconds)
XF = 2.0         # crossfade used to make the loop seamless
rng = np.random.default_rng(7)

def n(sec): return int(sec * SR)
def white(sec): return rng.standard_normal(n(sec))
def pink(sec):
    x = np.fft.rfft(white(sec)); f = np.fft.rfftfreq(n(sec), 1 / SR); f[0] = f[1]
    return np.fft.irfft(x / np.sqrt(f), n(sec))
def brown(sec):
    x = np.fft.rfft(white(sec)); f = np.fft.rfftfreq(n(sec), 1 / SR); f[0] = f[1]
    return np.fft.irfft(x / f, n(sec))
def bp(x, lo, hi, order=4): return signal.sosfilt(signal.butter(order, [lo, hi], "bandpass", fs=SR, output="sos"), x)
def lp(x, fc, order=4): return signal.sosfilt(signal.butter(order, fc, "lowpass", fs=SR, output="sos"), x)
def hp(x, fc, order=4): return signal.sosfilt(signal.butter(order, fc, "highpass", fs=SR, output="sos"), x)
def norm(x, peak=1.0): return x / (np.max(np.abs(x)) + 1e-9) * peak
def slow_noise(sec, rate_hz, lo=0.0, hi=1.0):
    """Smooth random curve changing roughly rate_hz times per second."""
    pts = rng.random(int(sec * rate_hz) + 4)
    t = np.linspace(0, len(pts) - 3, n(sec))
    from scipy.interpolate import CubicSpline
    c = CubicSpline(np.arange(len(pts)), pts)(t)
    c = (c - c.min()) / (np.ptp(c) + 1e-9)
    return lo + (hi - lo) * c
def place(buf, ev, at):
    i = int(at * SR); j = min(len(buf), i + len(ev))
    if i < len(buf): buf[i:j] += ev[: j - i]
def env_ad(sec, a, d_shape=4.0):
    t = np.linspace(0, 1, max(n(sec), 2)); ai = max(int(a * len(t)), 1)
    e = np.ones_like(t); e[:ai] = np.linspace(0, 1, ai); e[ai:] = np.exp(-d_shape * np.linspace(0, 1, len(t) - ai))
    return e
def make_loop(x):
    """x has LEN+XF seconds; crossfade the tail into the head -> seamless loop."""
    L, X = n(LEN), n(XF)
    out = x[:L].copy(); fade = np.sin(np.linspace(0, np.pi / 2, X)) ** 2
    out[:X] = x[:X] * fade + x[L:L + X] * (1 - fade)
    return out
def tone_sweep(dur, f0, f1, harm=(1.0, 0.15), curve="exp"):
    t = np.arange(n(dur)) / SR
    f = f0 * (f1 / f0) ** (t / dur) if curve == "exp" else f0 + (f1 - f0) * t / dur
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = sum(a * np.sin((k + 1) * ph) for k, a in enumerate(harm))
    return y * np.sin(np.pi * np.linspace(0, 1, len(t))) ** 1.5

T = LEN + XF

def water_stream():
    base = bp(pink(T), 300, 5000) * slow_noise(T, 3, 0.6, 1.0)
    bubbles = np.zeros(n(T))
    for at in np.cumsum(rng.exponential(1 / 45, 2000)):
        if at > T: break
        d = rng.uniform(0.006, 0.03); f0 = rng.uniform(500, 2200)
        place(bubbles, tone_sweep(d, f0, f0 * rng.uniform(1.4, 2.4), harm=(1,)) * env_ad(d, 0.1, 5) * rng.uniform(0.2, 1), at)
    return norm(base, 0.6) + norm(hp(bubbles, 400), 0.35)

def sea_waves():
    rumble = lp(brown(T), 400) ; rumble = norm(rumble, 0.25)
    out = np.zeros(n(T)); at = -2.0
    while at < T:
        dur = rng.uniform(6, 9)
        t = np.linspace(0, 1, n(dur))
        swell = np.where(t < 0.35, (t / 0.35) ** 2, np.exp(-(t - 0.35) * 3.2))
        hiss = bp(white(dur), 250, 9000) * swell ** 1.5
        crash = hp(white(dur), 1500) * np.exp(-((t - 0.36) / 0.06) ** 2) * 0.6
        body = lp(pink(dur), 1200) * swell
        ev = norm(hiss, 0.6) + crash * 0.5 + norm(body, 0.7)
        if at < 0: place(out, ev[n(-at):], 0)
        else: place(out, ev, at)
        at += rng.uniform(5.5, 8.0)
    return out + rumble

def bird_phrase(species):
    if species == 0:   # descending trill
        notes = []; f = rng.uniform(3500, 5000)
        for _ in range(rng.integers(5, 12)):
            notes.append(tone_sweep(0.05, f * 1.15, f * 0.8)); notes.append(np.zeros(n(0.025))); f *= 0.95
        return np.concatenate(notes)
    if species == 1:   # two-note "tee-oo"
        a = tone_sweep(0.16, 3200, 3600, curve="lin"); b = tone_sweep(0.22, 2600, 2300, curve="lin")
        return np.concatenate([a, np.zeros(n(0.06)), b])
    if species == 2:   # warbling song
        dur = rng.uniform(0.8, 1.6); t = np.arange(n(dur)) / SR
        fc = rng.uniform(2500, 4000); f = fc + 700 * np.sin(2 * np.pi * rng.uniform(14, 25) * t) + 500 * np.sin(2 * np.pi * 3 * t)
        y = np.sin(2 * np.pi * np.cumsum(f) / SR) * slow_noise(dur, 12, 0, 1) ** 2
        return y * np.sin(np.pi * np.linspace(0, 1, len(t)))
    # short chips
    chips = []
    for _ in range(rng.integers(2, 5)):
        f = rng.uniform(4000, 6500); chips += [tone_sweep(0.03, f, f * 0.7), np.zeros(n(rng.uniform(0.08, 0.2)))]
    return np.concatenate(chips)

def birds(rate=1.4, species=(0, 1, 2, 3)):
    out = np.zeros(n(T)); at = 0.2
    while at < T:
        sp = rng.choice(species); ph = bird_phrase(sp) * rng.uniform(0.3, 1.0)
        place(out, ph, at); at += rng.exponential(1 / rate) + len(ph) / SR
    # a touch of space
    ir = white(0.4) * np.exp(-np.linspace(0, 8, n(0.4))); wet = signal.fftconvolve(out, ir)[: len(out)]
    return out + norm(wet, 0.25 * np.max(np.abs(out))) + norm(bp(pink(T), 200, 2000), 0.03)

def single_bird(): return birds(rate=0.6, species=(1,))

def wind():
    X = signal.stft(white(T), SR, nperseg=2048)[2]
    frames = X.shape[1]; freqs = np.fft.rfftfreq(2048, 1 / SR)
    centre = slow_noise(T, 0.4, 250, 900); gust = slow_noise(T, 0.3, 0.25, 1.0)
    ci = np.interp(np.linspace(0, len(centre) - 1, frames), np.arange(len(centre)), centre)
    gi = np.interp(np.linspace(0, len(gust) - 1, frames), np.arange(len(gust)), gust)
    shape = np.exp(-((freqs[:, None] - ci[None, :]) / (ci[None, :] * 0.35)) ** 2) * gi[None, :]
    shape += 0.15 * np.exp(-freqs[:, None] / 300)
    y = signal.istft(X * shape, SR, nperseg=2048)[1][: n(T)]
    return y

def cicadas():
    carrier = bp(white(T), 4200, 7000)
    t = np.arange(n(T)) / SR
    pulses = (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 95 * t))) * (0.6 + 0.4 * np.sin(2 * np.pi * 7 * t))
    swell = slow_noise(T, 0.25, 0.35, 1.0)
    second = bp(white(T), 3500, 5200) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 61 * t + 1))) * slow_noise(T, 0.2, 0.0, 0.7)
    return carrier * pulses * swell + 0.6 * second

VOWELS = [(730, 1090, 2440), (270, 2290, 3010), (530, 1840, 2480), (570, 840, 2410), (300, 870, 2240), (660, 1720, 2410)]
def syllable(f0):
    dur = rng.uniform(0.11, 0.24); t = np.arange(n(dur)) / SR
    f = f0 * (1 + 0.08 * np.sin(2 * np.pi * rng.uniform(2, 5) * t)) * rng.uniform(0.95, 1.05)
    ph = np.cumsum(f) / SR; src = (ph % 1.0) * 2 - 1  # sawtooth "glottis"
    src += 0.15 * rng.standard_normal(len(t))
    F = VOWELS[rng.integers(len(VOWELS))]; y = np.zeros_like(src)
    for k, fc in enumerate(F):
        y += signal.sosfilt(signal.butter(2, [fc * 0.9, fc * 1.1], "bandpass", fs=SR, output="sos"), src) / (k + 1)
    return y * np.sin(np.pi * np.linspace(0, 1, len(t))) ** 0.7

def people_chatter():
    out = np.zeros(n(T))
    for v in range(6):
        f0 = rng.choice([rng.uniform(95, 140), rng.uniform(180, 240)]); at = rng.uniform(0, 2)
        while at < T:
            word = np.concatenate([syllable(f0) for _ in range(rng.integers(2, 6))])
            place(out, word * rng.uniform(0.3, 1.0) * (0.4 + 0.6 * (v < 2)), at)
            at += len(word) / SR + rng.choice([rng.uniform(0.05, 0.2), rng.uniform(0.6, 2.5)], p=[0.7, 0.3])
    out = lp(out, 3200)
    ir = white(0.6) * np.exp(-np.linspace(0, 7, n(0.6))); wet = signal.fftconvolve(out, ir)[: len(out)]
    return out + norm(wet, 0.3 * np.max(np.abs(out)))

def car_pass(dur):
    t = np.linspace(-1, 1, n(dur)); e = 1 / (1 + (t * 3) ** 2)
    return (bp(pink(dur), 80, 1500) + 0.3 * bp(white(dur), 1500, 5000) * e) * e

def city_ambience():
    out = norm(lp(brown(T), 300), 0.4) + norm(bp(pink(T), 300, 3000), 0.08)
    at = 0.0
    while at < T:
        d = rng.uniform(5, 9); place(out, norm(car_pass(d), rng.uniform(0.15, 0.4)), at); at += rng.uniform(2, 5)
    return out

def traffic():
    out = norm(lp(brown(T), 200), 0.3); at = 0.0
    while at < T:
        d = rng.uniform(3, 6); place(out, norm(car_pass(d), rng.uniform(0.5, 1.0)), at); at += rng.uniform(1, 3)
    return out

def plastic_rustle():
    out = np.zeros(n(T)); at = 0.5
    while at < T:
        burst = rng.uniform(0.4, 1.4); m = int(burst * rng.uniform(150, 400))
        for c in at + np.sort(rng.random(m)) * burst:
            d = rng.uniform(0.002, 0.012); place(out, white(d) * env_ad(d, 0.05, 6) * rng.uniform(0.1, 1), c)
        at += burst + rng.uniform(2.0, 5.0)
    return hp(out, 1800) + norm(hp(white(T), 3000), 0.01)

def hum(base, buzz):
    t = np.arange(n(T)) / SR
    y = sum(a * np.sin(2 * np.pi * base * k * t + rng.random() * 6) for k, a in [(1, 0.5), (2, 1.0), (3, 0.35), (4, 0.2), (6, 0.1)])
    return y * slow_noise(T, 0.5, 0.85, 1.0) + buzz * bp(white(T), 1500, 6000) * (0.5 + 0.5 * np.sin(2 * np.pi * 100 * t)) ** 4

def lamp_hum(): return hum(50, 0.12)
def power_hum():
    y = hum(50, 0.5); crackle = np.zeros(n(T))
    for at in np.cumsum(rng.exponential(1 / 6, 300)):
        if at > T: break
        place(crackle, white(0.004) * rng.uniform(0.2, 1), at)
    return y + 0.6 * hp(crackle, 2000)

def fire():
    roar = norm(lp(brown(T), 500), 0.5) * slow_noise(T, 1.5, 0.6, 1.0)
    pops = np.zeros(n(T))
    for at in np.cumsum(rng.exponential(1 / 12, 600)):
        if at > T: break
        d = rng.uniform(0.003, 0.02); place(pops, white(d) * env_ad(d, 0.02, 8) * rng.uniform(0.1, 1) ** 2, at)
    return roar + norm(hp(pops, 800), 0.9)

CLIPS = {
    "water_stream": water_stream, "sea_waves": sea_waves, "birds": birds, "bird": single_bird,
    "wind": wind, "cicadas": cicadas, "people_chatter": people_chatter, "city_ambience": city_ambience,
    "traffic": traffic, "plastic_rustle": plastic_rustle, "lamp_hum": lamp_hum, "power_hum": power_hum, "fire": fire,
}
# Target loudness (RMS dBFS) so categories sit sensibly against each other.
LOUDNESS = {"sea_waves": -16, "water_stream": -18, "wind": -20, "birds": -22, "bird": -24, "people_chatter": -22,
            "city_ambience": -22, "traffic": -20, "cicadas": -24, "plastic_rustle": -26, "lamp_hum": -30, "power_hum": -28, "fire": -18}

if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)
    for name, fn in CLIPS.items():
        x = make_loop(np.asarray(fn(), dtype=np.float64))
        x -= np.mean(x)
        rms = np.sqrt(np.mean(x ** 2)); x *= 10 ** (LOUDNESS[name] / 20) / (rms + 1e-12)
        peak = np.max(np.abs(x))
        if peak > 0.89: x *= 0.89 / peak
        wavfile.write(os.path.join(out_dir, f"{name}.wav"), SR, (x * 32767).astype(np.int16))
        print(f"{name}.wav  rms {20*np.log10(np.sqrt(np.mean(x**2))):.1f} dBFS  peak {20*np.log10(np.max(np.abs(x))):.1f} dBFS")
