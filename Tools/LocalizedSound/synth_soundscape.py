#!/usr/bin/env python3
"""
Procedural soundscape generator for the localized memory sounds.

Every category gets
  beds/   (and beds_<flavor>/)  long seamless loops (60-90 s) - background layer
  shots/  (and shots_<flavor>/) short distinct one-off details that
                                LocalizedSoundController scatters around the
                                source at random times and positions
so nothing audibly repeats. Voices are made with espeak-ng + MBROLA diphone
voices (apt install espeak-ng mbrola mbrola-it3 mbrola-it4 mbrola-us1 ...).

  python3 Tools/LocalizedSound/synth_soundscape.py <Assets/Resources/LocalizedSounds>
Writes .ogg (Vorbis) + Unity .meta files (beds stream, shots stay in memory).
"""
import os, sys, subprocess, tempfile, uuid, hashlib
import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.interpolate import CubicSpline

SR = 44100
rng = np.random.default_rng(20261210)

# ------------------------------------------------------------- primitives
def N(sec): return max(int(round(sec * SR)), 1)
def t_axis(sec): return np.arange(N(sec)) / SR
def white(sec): return rng.standard_normal(N(sec))
def _shaped(sec, power):
    x = np.fft.rfft(white(sec)); f = np.fft.rfftfreq(N(sec), 1 / SR); f[0] = f[1]
    return np.fft.irfft(x / f ** power, N(sec))
def pink(sec): return _shaped(sec, 0.5)
def brown(sec): return _shaped(sec, 1.0)
def _sos(kind, fc, order=4): return signal.butter(order, fc, kind, fs=SR, output="sos")
def bp(x, lo, hi, order=4): return signal.sosfilt(_sos("bandpass", [lo, min(hi, SR / 2 - 100)], order), x)
def lp(x, fc, order=4): return signal.sosfilt(_sos("lowpass", min(fc, SR / 2 - 100), order), x)
def hp(x, fc, order=4): return signal.sosfilt(_sos("highpass", fc, order), x)
def peak(x, p=1.0): m = np.max(np.abs(x)); return x * (p / m) if m > 0 else x
def rms_db(x): return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)
def to_rms(x, db): return x * 10 ** ((db - rms_db(x)) / 20)
def smooth_rand(sec, rate, lo=0., hi=1.):
    k = int(sec * rate) + 4; pts = rng.random(k)
    c = CubicSpline(np.arange(k), pts)(np.linspace(0, k - 3, N(sec)))
    c = (c - c.min()) / (np.ptp(c) + 1e-9); return lo + (hi - lo) * c
def place(buf, ev, at, gain=1.0):
    i = int(at * SR)
    if i >= len(buf) or i + len(ev) <= 0: return
    s = max(0, -i); i = max(i, 0); j = min(len(buf), i + len(ev) - s)
    buf[i:j] += gain * ev[s:s + (j - i)]
def env(sec, attack=0.01, release=None, shape=4.0):
    n = N(sec); e = np.ones(n); a = max(int(attack * SR), 1)
    e[:a] = np.linspace(0, 1, a) ** 2
    if release is None:
        e[a:] = np.exp(-shape * np.linspace(0, 1, n - a))
    else:
        r = min(int(release * SR), n - a); e[n - r:] *= np.linspace(1, 0, r) ** 2
    return e
def hann(sec): return np.sin(np.pi * np.linspace(0, 1, N(sec))) ** 2
def fade(x, fi=0.02, fo=0.05):
    x = x.copy(); a, b = N(fi), N(fo)
    x[:a] *= np.linspace(0, 1, a); x[-b:] *= np.linspace(1, 0, b); return x
def osc(freq, harm=(1.0,), phase0=None):
    """freq: array (Hz) per sample. Additive oscillator."""
    ph = 2 * np.pi * np.cumsum(freq) / SR
    if phase0 is None: phase0 = rng.random() * 6.28
    y = np.zeros_like(ph)
    for k, a in enumerate(harm):
        y += a * np.sin((k + 1) * ph + phase0 * (k + 1))
    return y
def sweep(sec, f0, f1, curve="exp"):
    t = np.linspace(0, 1, N(sec))
    return f0 * (f1 / f0) ** t if curve == "exp" else f0 + (f1 - f0) * t
def glottal(f0_curve, open_q=0.6, breath=0.08):
    """Band-limited-ish glottal pulse train following an f0 curve."""
    ph = np.cumsum(f0_curve) / SR % 1.0
    g = np.where(ph < open_q, np.sin(np.pi * ph / open_q) ** 2, 0.0)
    g = np.diff(g, prepend=0) * 30
    return g + breath * rng.standard_normal(len(g)) * (0.3 + 0.7 * (ph < open_q))
def formants(x, F, bw=1.0):
    y = np.zeros_like(x)
    for k, fc in enumerate(F):
        w = (60 + 40 * k) * bw
        y += signal.sosfilt(signal.butter(2, [max(fc - w, 30), fc + w], "bandpass", fs=SR, output="sos"), x) / (1 + 0.6 * k)
    return y
def reverb(x, sec=1.2, wet=0.25, damp=4000, predelay=0.015):
    ir = white(sec) * np.exp(-np.linspace(0, 6.9, N(sec))); ir = lp(ir, damp, 2)
    ir = np.concatenate([np.zeros(N(predelay)), ir]); ir /= np.sqrt(np.sum(ir ** 2))
    w = signal.fftconvolve(x, ir)[: len(x) + N(sec)]
    d = np.concatenate([x, np.zeros(len(w) - len(x))])
    return d * (1 - wet) + w * wet * 0.6
def distance(x, meters):
    """Air absorption + level for a source at some distance."""
    fc = 16000 / (1 + meters / 25)
    return lp(x, max(fc, 1500), 2) / (1 + meters / 8)
def loopify(x, length, xf=3.0):
    L, X = N(length), N(xf); out = x[:L].copy()
    f = np.sin(np.linspace(0, np.pi / 2, X)) ** 2
    out[:X] = x[:X] * f + x[L:L + X] * (1 - f); return out
def doppler_pass(src_fn, dur, speed=12.0, closest=8.0, f_scale=1.0):
    """Moving source passing by: returns mono with doppler pitch, level and air absorption."""
    t = t_axis(dur) - dur / 2; x = speed * t; d = np.sqrt(x ** 2 + closest ** 2)
    vr = speed * x / d; factor = 343 / (343 + vr)
    sig = src_fn(factor * f_scale, dur)
    g = 1 / (d / closest); y = sig * g
    # time-varying air absorption: blend of two filters
    far = lp(y, 2500, 2); w = np.clip((d - closest) / (speed * dur / 2), 0, 1)
    return y * (1 - w) + far * w

# ------------------------------------------------------------------ BIRDS
def tone_note(sec, f0, f1, harm=(1, .12, .04), vib=(0, 0), curve="exp", attack=0.15):
    f = sweep(sec, f0, f1, curve)
    if vib[0]: f = f * (1 + vib[1] * np.sin(2 * np.pi * vib[0] * t_axis(sec)))
    y = osc(f, harm); a = np.sin(np.pi * np.linspace(0, 1, len(y))) ** (0.6 if attack > .1 else 0.3)
    return y * a
def seq(parts):
    return np.concatenate(parts)
def gap(sec): return np.zeros(N(sec))

def bird_blackbird():
    p = []
    base = rng.uniform(1700, 2300)
    for _ in range(rng.integers(5, 9)):
        f = base * rng.choice([1, 1.12, 1.26, 1.33, 1.5, 0.89])
        d = rng.uniform(0.08, 0.22)
        p += [tone_note(d, f, f * rng.uniform(0.85, 1.2), harm=(1, .2, .05), vib=(rng.uniform(20, 40), .015)), gap(rng.uniform(0.02, 0.07))]
    # squeaky twitter ending
    for _ in range(rng.integers(3, 7)):
        f = rng.uniform(4500, 7000); p += [tone_note(0.03, f, f * 0.7, harm=(1, .1)), gap(0.015)]
    return seq(p)
def bird_great_tit():
    a, b = rng.uniform(4800, 5800), rng.uniform(3300, 3900); p = []
    for _ in range(rng.integers(3, 6)):
        p += [tone_note(0.07, a, a * 0.97, harm=(1, .1), attack=0.05), gap(0.03), tone_note(0.09, b, b * 1.02, harm=(1, .1), attack=0.05), gap(0.11)]
    return seq(p)
def bird_chaffinch():
    p = []; f = rng.uniform(5200, 6200); n = rng.integers(8, 13); dt = 0.09
    for i in range(n):
        p += [tone_note(0.035, f, f * 0.75, harm=(1, .15)), gap(dt)]; f *= 0.965; dt = max(0.035, dt * 0.88)
    p += [gap(0.04), tone_note(0.12, 3200, 4800, curve="lin", harm=(1, .2)), tone_note(0.18, 4600, 2400, harm=(1, .2))]
    return seq(p)
def bird_robin():
    p = []
    for _ in range(rng.integers(8, 16)):
        f = rng.uniform(2500, 8000); d = rng.uniform(0.03, 0.12)
        p += [tone_note(d, f, f * rng.uniform(0.6, 1.5), harm=(1, .08), vib=(rng.uniform(0, 60), .03)), gap(rng.uniform(0.01, 0.06))]
    return seq(p) * 0.8
def bird_wood_pigeon():
    def coo(d, f): 
        y = tone_note(d, f, f * 0.93, harm=(1, .35, .12, .05), attack=0.3)
        return lp(y + 0.05 * bp(white(d), 300, 900) * hann(d), 1200)
    f = rng.uniform(420, 480)
    return seq([coo(0.35, f), gap(0.12), coo(0.6, f * 1.08), gap(0.1), coo(0.3, f), gap(0.1), coo(0.3, f), gap(0.35), coo(0.3, f * 0.95)])
def bird_crow():
    p = []
    for _ in range(rng.integers(2, 5)):
        d = rng.uniform(0.25, 0.4); f = sweep(d, rng.uniform(700, 850), rng.uniform(550, 650))
        g = glottal(f * (1 + 0.04 * rng.standard_normal(len(f))), open_q=0.4, breath=0.4)
        y = formants(g, (1100, 1900, 3000), bw=2.5) * env(d, 0.02, release=0.1)
        p += [y, gap(rng.uniform(0.25, 0.45))]
    return reverb(seq(p), 0.8, 0.2)
def bird_woodpecker():
    n = rng.integers(14, 24); rate = rng.uniform(15, 20); dur = n / rate + 0.3; y = np.zeros(N(dur))
    for i in range(n):
        hit = bp(white(0.03), 700, 2500, 2) * env(0.03, 0.001, shape=12) * (1 - 0.5 * i / n)
        hit += 0.6 * osc(np.full(N(0.03), rng.uniform(900, 1100))) * env(0.03, 0.001, shape=10)
        place(y, hit, i / rate)
    return reverb(y, 1.0, 0.35)
def bird_cuckoo():
    f = rng.uniform(680, 760); p = []
    for _ in range(rng.integers(2, 5)):
        p += [tone_note(0.18, f, f * 0.98, harm=(1, .15, .05), attack=0.3), gap(0.08), tone_note(0.32, f * 0.8, f * 0.78, harm=(1, .15, .05), attack=0.3), gap(0.5)]
    return reverb(seq(p), 1.4, 0.3)
def bird_swallow():
    p = []
    for _ in range(rng.integers(10, 20)):
        if rng.random() < 0.2:
            d = 0.15; p += [bp(white(d), 3000, 7000) * (0.5 + 0.5 * np.sin(2 * np.pi * 120 * t_axis(d))) * hann(d) * 0.4]
        else:
            f = rng.uniform(3500, 7500); p += [tone_note(0.03, f, f * rng.uniform(0.7, 1.3), harm=(1, .1))]
        p += [gap(rng.uniform(0.02, 0.07))]
    return seq(p) * 0.7
def bird_sparrow():
    p = []
    for _ in range(rng.integers(3, 9)):
        d = rng.uniform(0.06, 0.12); f = sweep(d, rng.uniform(3000, 4000), rng.uniform(4200, 5200), "lin")
        y = osc(f, (1, .5, .25)) * hann(d) + 0.15 * bp(white(d), 3000, 8000) * hann(d)
        p += [y, gap(rng.uniform(0.1, 0.35))]
    return seq(p)
def bird_magpie():
    p = []
    for _ in range(rng.integers(5, 10)):
        d = 0.07; f = np.full(N(d), rng.uniform(1300, 1600))
        y = formants(glottal(f, 0.3, 0.6), (1800, 3200, 4500), 3) * env(d, 0.004, shape=6)
        p += [y, gap(0.06)]
    return reverb(seq(p), 0.6, 0.2)
def bird_chough():   # alpine chough: whistly downward "chiaow"
    p = []
    for _ in range(rng.integers(1, 4)):
        d = rng.uniform(0.25, 0.4)
        y = tone_note(d, rng.uniform(3200, 3800), rng.uniform(1700, 2100), harm=(1, .3, .1), attack=0.08)
        y += 0.12 * bp(white(d), 2000, 6000) * hann(d); p += [y, gap(rng.uniform(0.3, 0.9))]
    return reverb(seq(p), 2.2, 0.45, damp=3000)   # big mountain space
def bird_raven():
    d = rng.uniform(0.35, 0.5); f = sweep(d, rng.uniform(330, 380), rng.uniform(260, 300))
    y = formants(glottal(f, 0.35, 0.35), (700, 1300, 2400), 2) * env(d, 0.03, release=0.12)
    return reverb(seq([y, gap(0.4), y * 0.8]), 2.5, 0.45, damp=2500)
def bird_swift_flock():   # screaming swifts racing past (towns, summer)
    dur = rng.uniform(1.6, 2.6); y = np.zeros(N(dur))
    for _ in range(rng.integers(3, 6)):
        d = rng.uniform(0.4, 0.9); f = sweep(d, rng.uniform(5500, 6500), rng.uniform(4500, 5500)) * (1 + 0.02 * np.sin(2 * np.pi * 70 * t_axis(d)))
        s = osc(f, (1, .3)) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 45 * t_axis(d)))) * hann(d)
        place(y, s + 0.1 * bp(white(d), 4000, 9000) * hann(d), rng.uniform(0, dur - d))
    return lp(y, 9000)
def gull_call():
    """Herring-gull style: a long 'kyow' followed by laughing 'ha-ha-ha'."""
    p = []
    d = rng.uniform(0.35, 0.5); f = sweep(d, rng.uniform(1300, 1500), rng.uniform(700, 850))
    g = glottal(f, 0.35, 0.25); y = formants(g, (1600, 2700, 3800), 2.5) * env(d, 0.03, release=0.1)
    p += [y, gap(0.15)]
    for i in range(rng.integers(3, 8)):
        d = rng.uniform(0.12, 0.17); f = np.full(N(d), rng.uniform(950, 1150) * (1 - 0.02 * i))
        p += [formants(glottal(f, 0.35, 0.3), (1500, 2600, 3600), 2.5) * env(d, 0.01, release=0.05), gap(rng.uniform(0.05, 0.09))]
    return reverb(seq(p), 1.5, 0.3, damp=5000)

def chorus_bed(length, calls=None, rate=1.6, dist=(25, 90), leaves=0.15):
    """Distant bird chorus built from the individual species calls."""
    calls = calls or [bird_blackbird, bird_great_tit, bird_chaffinch, bird_robin, bird_sparrow, bird_wood_pigeon, bird_swallow]
    T = length + 3; out = np.zeros(N(T)); at = 0.0
    while at < T:
        ev = distance(calls[rng.integers(len(calls))](), rng.uniform(*dist))
        place(out, ev, at, rng.uniform(0.4, 1.0)); at += rng.exponential(1 / rate)
    out = reverb(out, 1.6, 0.35, damp=4500)[: N(T)]
    out += peak(hp(white(T), 2500) * smooth_rand(T, 1.0, 0, 1) ** 4, 1) * leaves * np.max(np.abs(out))
    return loopify(out, length)

# ---------------------------------------------------------------- WATER / SEA
def bubble(f0, d=None):
    d = d or rng.uniform(0.01, 0.05); f = f0 * (1 + 2.5 * t_axis(d) / d * 0.3)
    return osc(f) * np.exp(-t_axis(d) / (d * 0.3))
def plop():
    y = seq([bp(white(0.008), 1000, 6000) * 0.3, bubble(rng.uniform(300, 900), rng.uniform(0.05, 0.12))])
    return reverb(y, 0.4, 0.15)
def gurgle():
    dur = rng.uniform(0.6, 1.6); y = np.zeros(N(dur))
    for at in np.sort(rng.random(rng.integers(8, 25))) * (dur - 0.1):
        place(y, bubble(rng.uniform(150, 600)), at, rng.uniform(0.3, 1))
    return lp(y, 3000)
def trickle_burst():
    dur = rng.uniform(1.0, 2.5); y = np.zeros(N(dur))
    for at in np.cumsum(rng.exponential(1 / 70, 400)):
        if at > dur - 0.06: break
        place(y, bubble(rng.uniform(1000, 3500), rng.uniform(0.005, 0.02)), at, rng.uniform(0.1, 1))
    return y * hann(dur) + 0.2 * bp(white(dur), 800, 6000) * hann(dur)
def fish_splash():
    y = bp(white(0.3), 300, 8000) * env(0.3, 0.003, shape=8)
    y2 = np.zeros(N(0.8)); place(y2, y, 0)
    for at in rng.uniform(0.05, 0.5, 10): place(y2, bubble(rng.uniform(500, 2000)), at, 0.4)
    return reverb(y2, 0.6, 0.2)
def stream_bed(length, flow=1.0, seed_shift=0):
    T = length + 3; base = bp(pink(T), 250, 5500) * smooth_rand(T, 0.7, 0.55, 1.0)
    low = lp(brown(T), 300) * 0.4
    b = np.zeros(N(T))
    for at in np.cumsum(rng.exponential(1 / (40 * flow), int(T * 60 * flow))):
        if at > T: break
        place(b, bubble(rng.uniform(400, 2600)), at, rng.uniform(0.1, 1) ** 2)
    x = peak(base, 0.6) + peak(low, 0.25) + peak(hp(b, 300), 0.4)
    return loopify(x, length)
def wave_event(dur, size=1.0):
    t = np.linspace(0, 1, N(dur))
    swell = np.where(t < 0.33, (t / 0.33) ** 2.2, np.exp(-(t - 0.33) * 3.0))
    hiss = bp(white(dur), 300, 11000) * swell ** 1.4
    crash = hp(white(dur), 1200) * np.exp(-((t - 0.34) / 0.05) ** 2) * size
    body = lp(pink(dur), 900) * swell
    fizz = hp(white(dur), 4000) * np.clip((t - 0.35) / 0.1, 0, 1) * np.exp(-(t - 0.35) * 5) * 0.4
    return peak(hiss, .55) + crash * .6 + peak(body, .7) * size + fizz
def sea_bed(length, rough=False):
    T = length + 3; out = np.zeros(N(T)); at = -3.0
    while at < T:
        dur = rng.uniform(7, 11) if rough else rng.uniform(6, 9)
        size = rng.uniform(0.9, 1.6) if rough else rng.uniform(0.4, 1.0)
        ev = wave_event(dur, size)
        place(out, ev, at, rng.uniform(0.6, 1.0)); at += rng.uniform(3.5, 6.0) if rough else rng.uniform(5.5, 8.5)
    rumble = peak(lp(brown(T), 250 if rough else 180), 0.45 if rough else 0.25)
    if rough: rumble += peak(bp(pink(T), 200, 2000) * smooth_rand(T, 0.4, 0.5, 1), 0.35)
    return loopify(out + rumble, length)
def harbour_bed(length):   # distant bay: soft wash, rigging tinks, far engine
    T = length + 3; x = peak(lp(pink(T), 700) * smooth_rand(T, 0.15, 0.6, 1), 0.4)
    eng = osc(np.full(N(T), 38.0), (1, .6, .5, .3, .2)) * smooth_rand(T, 0.05, 0.1, 0.5)
    x += peak(lp(eng, 400), 0.12)
    for at in rng.uniform(0, T, 14):
        f = rng.uniform(2200, 3200)
        place(x, osc(np.full(N(1.2), f), (1, .4, .2)) * env(1.2, 0.001, shape=7) * 0.05, at)  # halyard tink
    return loopify(x, length)
def big_crash():
    d = rng.uniform(4, 6); return reverb(wave_event(d, rng.uniform(1.4, 2.0)), 0.8, 0.15)
def rock_wash():
    d = rng.uniform(2.5, 4); t = np.linspace(0, 1, N(d))
    hit = hp(white(d), 600) * np.exp(-((t - 0.1) / 0.04) ** 2) * 1.2
    spray = bp(white(d), 2000, 12000) * np.clip((t - 0.1) / 0.05, 0, 1) * np.exp(-(t - 0.1) * 6)
    slosh = lp(pink(d), 800) * np.exp(-((t - 0.15) / 0.2) ** 2)
    y = hit + 0.5 * spray + peak(slosh, 0.6)
    drip = np.zeros(N(d))
    for at in rng.uniform(0.4, d - 0.1, 25): place(drip, bubble(rng.uniform(600, 2500), 0.02), at, rng.uniform(0.05, 0.3))
    return y + drip
def pebble_backwash():
    d = rng.uniform(2.5, 4.0); y = np.zeros(N(d)); e = np.sin(np.pi * np.linspace(0, 1, N(d))) ** 1.5
    for at in np.cumsum(rng.exponential(1 / 400, 3000)):
        if at > d - 0.01: break
        c = bp(white(0.004), 2000, 9000, 2) * env(0.004, 0.0005, shape=10)
        place(y, c, at, rng.uniform(0.05, 1) * e[min(int(at * SR), len(e) - 1)])
    return y + 0.4 * peak(lp(pink(d), 1500) * e, 1)
def boat_horn():
    d = rng.uniform(1.8, 3.0); f = np.full(N(d), rng.uniform(130, 175))
    y = lp(osc(f, (1, .8, .6, .5, .4, .3, .2, .15)), 900) * env(d, 0.15, release=0.4)
    y = np.concatenate([y, np.zeros(N(2.5))]); return reverb(distance(y, 400), 3.0, 0.5, damp=1500)

# ---------------------------------------------------------------- WIND / INSECTS
def wind_bed(length, strength=1.0, centre=(250, 900)):
    T = length + 3; n_fft = 2048
    X = signal.stft(white(T), SR, nperseg=n_fft)[2]; frames = X.shape[1]; freqs = np.fft.rfftfreq(n_fft, 1 / SR)
    c = np.interp(np.linspace(0, 1, frames), np.linspace(0, 1, N(T)), smooth_rand(T, 0.35, *centre))
    g = np.interp(np.linspace(0, 1, frames), np.linspace(0, 1, N(T)), smooth_rand(T, 0.25, 0.25, 1.0) ** 1.5)
    shape = np.exp(-((freqs[:, None] - c) / (c * 0.4)) ** 2) * g + 0.12 * np.exp(-freqs[:, None] / 250)
    y = signal.istft(X * shape, SR, nperseg=n_fft)[1][: N(T)]
    leaves = hp(white(T), 3000) * smooth_rand(T, 1.5, 0, 1) ** 4 * 0.08 * strength
    return loopify(peak(y, 0.8) * strength + leaves, length)
def gust():
    d = rng.uniform(2.5, 5); e = hann(d) ** 1.3; c = sweep(d, rng.uniform(300, 500), rng.uniform(700, 1300), "lin")
    y = np.zeros(N(d)); blocks = 40; L = len(y) // blocks
    noise = white(d)
    for i in range(blocks):
        s = slice(i * L, (i + 1) * L if i < blocks - 1 else len(y))
        fc = c[s].mean(); y[s] = bp(noise[max(0, s.start - 2000):s.stop], fc * 0.6, fc * 1.6, 2)[-(s.stop - s.start):]
    return lp(y, 4000) * e
def grass_rustle():
    d = rng.uniform(1.2, 3); e = smooth_rand(d, 6, 0, 1) ** 3 * hann(d)
    return hp(white(d), 2500) * e * 0.6 + bp(white(d), 800, 3000) * e * 0.2
def rock_whistle():
    d = rng.uniform(2, 4); f = smooth_rand(d, 2, 800, 1300)
    y = bp(white(d), 600, 1600) * 0.3 + osc(f) * 0.15 * smooth_rand(d, 3, 0, 1) ** 2
    return y * hann(d)
def cicada_bed(length):
    T = length + 3; t = t_axis(T); out = np.zeros(N(T))
    for k in range(4):   # a few individuals pulsing at different rates, fading in and out
        car = bp(white(T), rng.uniform(4000, 5000), rng.uniform(6500, 8000))
        pulses = (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * rng.uniform(80, 140) * t + rng.random() * 6))) ** 2
        swell = smooth_rand(T, rng.uniform(0.08, 0.2), 0, 1) ** 2
        out += car * pulses * swell / (1 + k * 0.5)
    return loopify(out, length)
def cicada_single():
    d = rng.uniform(3, 7); t = t_axis(d); e = np.clip(t / (d * 0.3), 0, 1) ** 2 * np.clip((d - t) / (d * 0.2), 0, 1)
    rate = rng.uniform(90, 160) * (1 + 0.3 * t / d)
    car = bp(white(d), rng.uniform(4200, 5200), rng.uniform(6800, 8500))
    return car * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * np.cumsum(rate) / SR))) * e
def grasshopper():
    d = rng.uniform(1.5, 3); y = np.zeros(N(d))
    for i in range(rng.integers(5, 14)):
        chirp = bp(white(0.12), 6000, 12000) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 45 * t_axis(0.12)))) * hann(0.12)
        place(y, chirp, i * rng.uniform(0.15, 0.25))
    return y

# ---------------------------------------------------------------- VOICES
PHRASES = {
    "es": ["¡Mira qué puesta de sol!", "¿Nos bañamos o qué?", "Pásame la toalla, porfa", "Está helada el agua", "Jaja, qué dices",
           "Vamos a por un helado", "Oye, ¿has traído la crema?", "Mañana volvemos, ¿vale?", "Qué bonito, ¿no?", "¡Venga, vamos!",
           "Ten cuidado con las olas", "¿Quién quiere una cerveza?", "Hace un calor tremendo", "Sácame una foto"],
    "fr": ["Il fait un vent pas possible!", "Regarde les vagues!", "On va boire un café?", "Attends-moi!", "C'est magnifique ici",
           "Tu as vu le surfeur?", "Allez, on rentre", "Fais attention au vélo", "J'ai froid, moi", "On revient demain?",
           "Ouah, quelle vue", "T'as les clés?"],
    "it": ["Dai che manca poco!", "Guarda che lago!", "Facciamo una pausa?", "Che vista pazzesca", "Hai l'acqua?",
           "Attento ai sassi", "Andiamo di là", "Sono stanchissimo", "Che bello qui", "Aspettami!", "Fammi una foto"],
    "en": ["Look at the monkey!", "Don't feed them!", "Can you take a picture?", "Wow, you can see Africa from here",
           "Hold on to your bag", "That's amazing", "Come on, let's go up", "Is that Spain over there?", "Careful!",
           "Oh my god, it's so close", "Where's the cable car?"],
}
VOICES = {"es": ["mb-es1", "mb-es2"], "fr": ["mb-fr1", "mb-fr4"], "it": ["mb-it3", "mb-it4"], "en": ["mb-us1", "mb-us2", "mb-us3", "mb-en1"]}
def tts(text, voice, speed=None, pitch=None):
    speed = speed or int(rng.uniform(150, 195)); pitch = pitch if pitch is not None else int(rng.uniform(25, 75))
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f: path = f.name
    subprocess.run(["espeak-ng", "-v", voice, "-s", str(speed), "-p", str(pitch), "-g", str(int(rng.uniform(0, 4))), "-w", path, text],
                   check=True, capture_output=True)
    sr, x = wavfile.read(path); os.unlink(path)
    x = x.astype(np.float64) / 32768
    if x.ndim > 1: x = x.mean(1)
    from math import gcd
    g = gcd(sr, SR); x = signal.resample_poly(x, SR // g, sr // g)
    # humanise: gentle random pitch drift (vibrato-free), breath noise, slight jitter
    x = np.trim_zeros(x, "fb") if np.any(x) else x
    x = lp(x, 7600, 6)                       # MBROLA voices are 16 kHz; remove aliasing fizz
    return fade(x, 0.015, 0.04)
def laugh(female=None):
    female = rng.random() < 0.5 if female is None else female
    f0 = rng.uniform(230, 330) if female else rng.uniform(120, 175); p = []
    n = rng.integers(4, 9)
    for i in range(n):
        d = rng.uniform(0.09, 0.14); f = np.full(N(d), f0 * (1.15 - 0.3 * i / n)) * (1 + 0.05 * rng.standard_normal())
        voiced = formants(glottal(f, 0.6, 0.25), (850, 1250, 2600) if female else (750, 1150, 2400), 1.4)
        asp = bp(white(d), 800, 5000) * 0.25
        p += [(peak(voiced, 1) + asp) * env(d, 0.012, release=0.04), bp(white(0.05), 600, 4000) * 0.08 * hann(0.05), gap(rng.uniform(0.04, 0.08))]
    p += [bp(white(0.35), 400, 3000) * env(0.35, 0.05, shape=3) * 0.15]   # breath in
    return seq(p)
def cough():
    d = 0.25; y = bp(white(d), 300, 4000) * env(d, 0.005, shape=7)
    return seq([y, gap(0.12), y * 0.7])
def voice_line(lang):
    v = rng.choice(VOICES[lang]); return tts(rng.choice(PHRASES[lang]), v)
def babble_bed(length, langs, voices=9, dist=(4, 20)):
    T = length + 3; out = np.zeros(N(T))
    for k in range(voices):
        lang = rng.choice(langs); voice = rng.choice(VOICES[lang]); sp = int(rng.uniform(145, 185)); pt = int(rng.uniform(25, 75))
        m = rng.uniform(*dist); at = rng.uniform(0, 4); track = np.zeros(N(T))
        while at < T:
            if rng.random() < 0.08: ev = laugh()
            else: ev = tts(rng.choice(PHRASES[lang]), voice, sp + int(rng.normal(0, 8)), pt)
            place(track, ev, at); at += len(ev) / SR + rng.choice([rng.uniform(0.2, 0.8), rng.uniform(1.5, 5.0)], p=[0.6, 0.4])
        out += distance(track, m)
    out = reverb(out, 0.9, 0.25, damp=5000)[: N(T)]
    return loopify(out, length)

# ---------------------------------------------------------------- FOOTSTEPS
def gravel_step():
    d = rng.uniform(0.12, 0.2); y = np.zeros(N(d)); e = env(d, 0.01, shape=5)
    for at in np.cumsum(rng.exponential(1 / 900, 400)):
        if at > d - 0.004: break
        place(y, bp(white(0.003), 800, 7000, 2) * env(0.003, 0.0003, shape=8), at, rng.uniform(0.1, 1) * e[int(at * SR)])
    return y + 0.4 * lp(white(d), 300) * env(d, 0.002, shape=12)
def footsteps_pass(walkers=2):
    dur = rng.uniform(5, 9); y = np.zeros(N(dur))
    for w in range(walkers):
        at = rng.uniform(0, 0.4); cadence = rng.uniform(0.5, 0.62)
        while at < dur - 0.3:
            place(y, gravel_step(), at, rng.uniform(0.6, 1)); at += cadence * rng.uniform(0.95, 1.05)
    return y * hann(dur) ** 0.5

# ---------------------------------------------------------------- CITY
def engine(f_scale, dur, rpm_hz=(28, 40), harm=(1, .7, .5, .35, .25, .15)):
    f = smooth_rand(dur, 0.6, *rpm_hz) * f_scale
    tone = osc(f, harm); tyre = bp(pink(dur), 300, 3000) * 0.5
    return lp(tone, 1500) + tyre
def car_pass():
    d = rng.uniform(5, 8); return doppler_pass(lambda fs, dd: engine(fs, dd), d, rng.uniform(10, 16), rng.uniform(6, 15))
def scooter_pass():   # two-stroke moped: buzzy, high revving
    def src(fs, dd):
        f = smooth_rand(dd, 1.5, 95, 140) * fs; ph = np.cumsum(f) / SR % 1
        buzz = (ph < 0.25).astype(float) - 0.25; buzz = bp(buzz, 150, 5000) + 0.2 * hp(white(dd), 2000)
        return buzz
    d = rng.uniform(4, 6); return doppler_pass(src, d, rng.uniform(9, 14), rng.uniform(6, 12))
def car_horn():
    pattern = [[0.15], [0.12, 0.12], [0.5]][rng.integers(3)]; p = []
    f1, f2 = rng.uniform(380, 420), rng.uniform(470, 520)
    for d in pattern:
        ft = np.full(N(d), 1.0)
        tone = np.sign(osc(ft * f1)) * 0.5 + np.sign(osc(ft * f2)) * 0.5
        p += [lp(tone, 3000) * env(d, 0.01, release=0.02), gap(0.1)]
    return reverb(distance(seq(p), 60), 1.2, 0.3)
def church_bell():
    tolls = rng.integers(2, 6); f0 = rng.uniform(280, 420); tot = tolls * 2.2 + 6; y = np.zeros(N(tot))
    partials = [(0.5, 1, 4.0), (1, .8, 2.5), (1.19, .6, 2.0), (1.5, .5, 1.6), (2.0, .7, 1.4), (2.51, .3, 1.0), (3.0, .2, .8), (4.07, .15, .5)]
    for i in range(tolls):
        bell = np.zeros(N(6))
        for r, a, dec in partials:
            bell += a * osc(np.full(N(6), f0 * r * (1 + rng.normal(0, 0.002)))) * np.exp(-t_axis(6) / dec)
        bell[:N(0.004)] += bp(white(0.004), 1000, 6000) * 0.5
        place(y, bell, i * 2.2)
    return reverb(distance(y, 300), 2.5, 0.45, damp=2500)
def dog_bark(dist_m=None):
    p = []
    big = rng.random() < 0.5; f0 = rng.uniform(250, 380) if big else rng.uniform(450, 650)
    for _ in range(rng.integers(1, 5)):
        d = rng.uniform(0.12, 0.2); f = sweep(d, f0 * 1.2, f0 * 0.8)
        y = formants(glottal(f, 0.4, 0.5), (900, 1700, 2800) if big else (1300, 2300, 3500), 2.2) * env(d, 0.008, release=0.05)
        p += [y, gap(rng.uniform(0.15, 0.4))]
    y = seq(p)
    return reverb(distance(y, dist_m if dist_m is not None else rng.uniform(40, 120)), 1.0, 0.35)
def siren_far():
    d = rng.uniform(5, 8); t = t_axis(d)
    f = np.where((t * 0.9) % 1 < 0.5, 650, 870).astype(float)
    y = lp(osc(f, (1, .5, .3, .2)), 3000) * hann(d)
    return reverb(distance(y, 600), 2.0, 0.5, damp=2000)
def shutter():
    d = rng.uniform(1.2, 2.2); y = np.zeros(N(d))
    for at in np.arange(0, d - 0.05, 1 / rng.uniform(18, 30)):
        place(y, bp(white(0.015), 400, 3000) * env(0.015, 0.001, shape=6), at, rng.uniform(0.4, 1))
    place(y, bp(white(0.08), 100, 1000) * env(0.08, 0.002, shape=5) * 2, d - 0.08)
    return reverb(distance(y, 30), 0.9, 0.3)
def town_bed(length, seaside=False):
    T = length + 3; x = peak(lp(brown(T), 250), 0.45) + peak(bp(pink(T), 250, 2500), 0.12)
    at = 0.0
    while at < T:
        ev = car_pass() if rng.random() < 0.7 else scooter_pass()
        place(x, distance(ev, rng.uniform(80, 250)), at, rng.uniform(0.6, 1.2)); at += rng.uniform(2, 6)
    if seaside: x += peak(lp(pink(T), 600) * smooth_rand(T, 0.12, 0.5, 1), 0.15)
    return loopify(reverb(x, 1.5, 0.3, damp=3000)[: N(T)], length)

# ---------------------------------------------------------------- MONKEY (Barbary macaque)
def macaque_grunt():
    p = []
    for _ in range(rng.integers(1, 4)):
        d = rng.uniform(0.08, 0.16); f = np.full(N(d), rng.uniform(140, 220))
        p += [formants(glottal(f, 0.5, 0.6), (500, 1100, 2400), 2) * env(d, 0.01, release=0.04), gap(rng.uniform(0.1, 0.3))]
    return seq(p)
def macaque_scream():
    d = rng.uniform(0.3, 0.7); f = sweep(d, rng.uniform(900, 1300), rng.uniform(1300, 1900), "lin") * (1 + 0.08 * np.sin(2 * np.pi * rng.uniform(8, 15) * t_axis(d)))
    y = formants(glottal(f, 0.3, 0.5), (1800, 3000, 4200), 3) * env(d, 0.02, release=0.1)
    return reverb(seq([y, gap(0.1), y[: len(y) // 2] * 0.7]), 0.8, 0.2)
def macaque_chatter():   # teeth-chatter / lip smacking
    d = rng.uniform(0.8, 1.6); y = np.zeros(N(d)); rate = rng.uniform(8, 13)
    for at in np.arange(0, d - 0.02, 1 / rate):
        place(y, bp(white(0.008), 1500, 7000, 2) * env(0.008, 0.0005, shape=8), at + rng.normal(0, 0.004), rng.uniform(0.5, 1))
    return y
def macaque_bark():
    d = 0.18; f = sweep(d, 420, 300)
    return formants(glottal(f, 0.4, 0.7), (700, 1300, 2600), 2.5) * env(d, 0.005, release=0.05)

# ---------------------------------------------------------------- SMALL THINGS
def crinkle(d=None, density=500):
    d = d or rng.uniform(0.4, 1.4); y = np.zeros(N(d)); e = smooth_rand(d, 8, 0, 1) ** 2 * hann(d) ** 0.5
    for at in np.cumsum(rng.exponential(1 / density, int(d * density * 2))):
        if at > d - 0.01: break
        cd = rng.uniform(0.001, 0.006); c = hp(white(cd), 1500, 2) * env(cd, 0.0002, shape=9)
        place(y, c, at, rng.uniform(0.05, 1) * e[int(at * SR)])
    return y
def bottle_crunch():
    d = rng.uniform(0.3, 0.7); y = crinkle(d, 300) * 0.6
    for at in rng.uniform(0, d - 0.05, rng.integers(2, 5)):
        crack = bp(white(0.03), 1500, 5000) * env(0.03, 0.001, shape=7) + 0.5 * osc(np.full(N(0.03), rng.uniform(2200, 3400))) * env(0.03, 0.001, shape=9)
        place(y, crack, at)
    return y
def bag_swish():
    d = rng.uniform(0.4, 0.8); return bp(white(d), 800, 7000) * hann(d) * 0.5 + crinkle(d, 200) * 0.5
def mains_hum(T, base=50, buzz=0.1):
    t = t_axis(T)
    y = sum(a * np.sin(2 * np.pi * base * k * t + rng.random() * 6) for k, a in [(1, .4), (2, 1.0), (3, .35), (4, .2), (6, .1)])
    return y * smooth_rand(T, 0.3, 0.85, 1.0) + buzz * bp(white(T), 1500, 6000) * (0.5 + 0.5 * np.sin(2 * np.pi * 100 * t)) ** 6
def filament_tick(): return reverb(bp(white(0.004), 2000, 8000) * env(0.004, 0.0002, shape=8), 0.5, 0.3)
def flicker_buzz():
    d = rng.uniform(0.2, 0.6); t = t_axis(d)
    return (bp(white(d), 1000, 5000) * (0.5 + 0.5 * np.sin(2 * np.pi * 100 * t)) ** 8 + 0.3 * np.sin(2 * np.pi * 100 * t)) * hann(d) * (rng.random(N(d)) > 0.02)
def corona_crackle():
    d = rng.uniform(0.5, 1.5); y = np.zeros(N(d))
    for at in np.cumsum(rng.exponential(1 / 60, 200)):
        if at > d - 0.01: break
        place(y, white(0.003) * env(0.003, 0.0002, shape=6), at, rng.uniform(0.1, 1) ** 2)
    return hp(y, 1500)
def wire_whistle():
    d = rng.uniform(2, 4); f = smooth_rand(d, 1, 520, 760)
    return osc(f, (1, .3)) * smooth_rand(d, 2, 0, 1) ** 3 * hann(d) * 0.4 + 0.1 * bp(white(d), 400, 1200) * hann(d)
def fire_pop():
    d = rng.uniform(0.01, 0.04); return hp(white(d), 700) * env(d, 0.0005, shape=9) * rng.uniform(0.4, 1)
def fire_bed(length):
    T = length + 3; x = peak(lp(brown(T), 500) * smooth_rand(T, 1.5, 0.6, 1.0), 0.5)
    for at in np.cumsum(rng.exponential(1 / 14, int(T * 20))):
        if at > T: break
        place(x, fire_pop(), at, 0.4)
    return loopify(x, length)
def room_tone(length):
    T = length + 3; return loopify(peak(lp(brown(T), 200), 0.3) + peak(bp(pink(T), 200, 1200), 0.05), length)

# ---------------------------------------------------------------- MANIFEST
# category -> {group: [(name, generator, count)]}; beds get length; levels in dB RMS
def beds(fn, n, lengths=(75, 90)):
    return [(f"bed_{i+1}", (lambda f=fn: f(float(rng.uniform(*lengths)))), 1) for i in range(n)]

MANIFEST = {
    "water_stream": {
        "beds": beds(lambda L: stream_bed(L, rng.uniform(0.8, 1.3)), 2),
        "shots": [("plop", plop, 6), ("gurgle", gurgle, 4), ("trickle", trickle_burst, 4), ("fish_splash", fish_splash, 2)],
    },
    "sea_waves": {
        "beds": beds(lambda L: sea_bed(L, False), 2),
        "beds_rough": beds(lambda L: sea_bed(L, True), 2),
        "beds_harbour": beds(harbour_bed, 2),
        "shots": [("gull", gull_call, 6), ("crash", big_crash, 3), ("rock_wash", rock_wash, 4), ("backwash", pebble_backwash, 3)],
        "shots_harbour": [("boat_horn", boat_horn, 2), ("gull", gull_call, 4)],
    },
    "birds": {
        "beds": beds(chorus_bed, 2),
        "beds_alpine": beds(lambda L: chorus_bed(L, [bird_chough, bird_raven, bird_sparrow], rate=0.25, dist=(60, 200), leaves=0.05), 1),
        "shots": [("blackbird", bird_blackbird, 3), ("great_tit", bird_great_tit, 2), ("chaffinch", bird_chaffinch, 3), ("robin", bird_robin, 3),
                  ("wood_pigeon", bird_wood_pigeon, 2), ("crow", bird_crow, 2), ("woodpecker", bird_woodpecker, 2), ("cuckoo", bird_cuckoo, 1),
                  ("sparrow", bird_sparrow, 2), ("magpie", bird_magpie, 1), ("swallow", bird_swallow, 2)],
        "shots_alpine": [("chough", bird_chough, 3), ("raven", bird_raven, 2), ("cuckoo", bird_cuckoo, 1)],
    },
    "bird": {"shots": [("blackbird", bird_blackbird, 2), ("robin", bird_robin, 2), ("sparrow", bird_sparrow, 2)]},
    "wind": {
        "beds": beds(lambda L: wind_bed(L, 1.0), 2),
        "beds_coastal": beds(lambda L: wind_bed(L, 1.3, (350, 1300)), 2),
        "shots": [("gust", gust, 5), ("grass", grass_rustle, 4), ("rock_whistle", rock_whistle, 2)],
    },
    "cicadas": {"beds": beds(cicada_bed, 2), "shots": [("cicada", cicada_single, 5), ("grasshopper", grasshopper, 4)]},
    "people_chatter": {
        "beds_es": beds(lambda L: babble_bed(L, ["es"]), 2), "shots_es": [("voice", lambda: voice_line("es"), 12)],
        "beds_fr": beds(lambda L: babble_bed(L, ["fr"], voices=6), 2), "shots_fr": [("voice", lambda: voice_line("fr"), 10)],
        "beds_it": beds(lambda L: babble_bed(L, ["it"], voices=4, dist=(6, 14)), 1), "shots_it": [("voice", lambda: voice_line("it"), 10)],
        "beds_en": beds(lambda L: babble_bed(L, ["en", "es"], voices=8), 2), "shots_en": [("voice", lambda: voice_line("en"), 10)],
        "shots": [("laugh", laugh, 6), ("cough", cough, 2)],
    },
    "footsteps": {"shots": [("gravel_pair", lambda: footsteps_pass(2), 4), ("gravel_single", lambda: footsteps_pass(1), 2)]},
    "city_ambience": {
        "beds": beds(lambda L: town_bed(L, False), 2), "beds_seaside": beds(lambda L: town_bed(L, True), 2),
        "shots": [("car", lambda: distance(car_pass(), 60), 3), ("scooter", lambda: distance(scooter_pass(), 50), 4), ("horn", car_horn, 3),
                  ("church_bell", church_bell, 2), ("dog", dog_bark, 4), ("siren", siren_far, 1), ("shutter", shutter, 2), ("swifts", bird_swift_flock, 3)],
    },
    "traffic": {"beds": beds(lambda L: town_bed(L, False), 1), "shots": [("car", car_pass, 4), ("scooter", scooter_pass, 3), ("horn", car_horn, 2)]},
    "monkey": {"shots": [("grunt", macaque_grunt, 5), ("scream", macaque_scream, 3), ("chatter", macaque_chatter, 4), ("bark", macaque_bark, 2)]},
    "dog": {"shots": [("bark", lambda: dog_bark(8), 5)]},
    "plastic_rustle": {"shots": [("crinkle", crinkle, 6), ("bottle", bottle_crunch, 3), ("swish", bag_swish, 3)]},
    "lamp_hum": {"beds": beds(lambda L: loopify(mains_hum(L + 3, 50, 0.12), L), 1, (60, 60)),
                 "shots": [("tick", filament_tick, 4), ("flicker", flicker_buzz, 3)]},
    "power_hum": {"beds": beds(lambda L: loopify(mains_hum(L + 3, 50, 0.5), L), 1, (60, 60)),
                  "shots": [("crackle", corona_crackle, 4), ("wire_whistle", wire_whistle, 3)]},
    "fire": {"beds": beds(fire_bed, 2), "shots": [("pop", lambda: seq([fire_pop(), gap(0.05)]), 6)]},
    "room": {"beds": beds(room_tone, 1, (60, 60)), "shots": [("tick", filament_tick, 2)]},
}
# loudness targets (dB RMS) for beds / shots
LEVEL = {"bed": -24.0, "shot": -20.0}
CAT_TRIM = {"sea_waves": 4, "water_stream": 2, "wind": 0, "birds": -1, "people_chatter": -1, "city_ambience": -2, "traffic": 0,
            "cicadas": -5, "plastic_rustle": -6, "lamp_hum": -10, "power_hum": -7, "fire": 1, "monkey": 0, "dog": 0, "footsteps": -4, "room": -14}

META = """fileFormatVersion: 2
guid: {guid}
AudioImporter:
  externalObjects: {{}}
  serializedVersion: 8
  defaultSettings:
    serializedVersion: 2
    loadType: {load}
    sampleRateSetting: 0
    sampleRateOverride: 44100
    compressionFormat: 1
    quality: 0.7
    conversionMode: 0
    preloadAudioData: 0
  platformSettingOverrides: {{}}
  forceToMono: 1
  normalize: 0
  loadInBackground: 1
  ambisonic: 0
  3D: 1
  userData: 
  assetBundleName: 
  assetBundleVariant: 
"""
FOLDER_META = """fileFormatVersion: 2
guid: {guid}
folderAsset: yes
DefaultImporter:
  externalObjects: {{}}
  userData: 
  assetBundleName: 
  assetBundleVariant: 
"""
def stable_guid(path):
    return hashlib.md5(("localized-sound/" + path).encode()).hexdigest()

def write_ogg(x, path):
    x = np.clip(x, -0.98, 0.98)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f: tmp = f.name
    wavfile.write(tmp, SR, (x * 32767).astype(np.int16))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:a", "libvorbis", "-q:a", "5", path], check=True)
    os.unlink(tmp)

def main(out_root, only=None):
    rel_root = "LocalizedSounds"
    os.makedirs(out_root, exist_ok=True)
    for cat, groups in MANIFEST.items():
        if only and cat not in only: continue
        for group, items in groups.items():
            d = os.path.join(out_root, cat, group); os.makedirs(d, exist_ok=True)
            is_bed = group.startswith("bed")
            for name, fn, count in items:
                for i in range(count):
                    x = np.asarray(fn(), dtype=np.float64); x -= x.mean()
                    if not is_bed: x = fade(np.concatenate([x, np.zeros(N(0.05))]), 0.003, 0.04)
                    x = to_rms(x, LEVEL["bed" if is_bed else "shot"] + CAT_TRIM.get(cat, 0))
                    if is_bed:
                        pk = np.max(np.abs(x))
                        if pk > 0.9: x *= 0.9 / pk
                    else:
                        x = peak(x, min(np.max(np.abs(x)), 0.9))
                    fname = f"{name}.ogg" if is_bed else f"{name}_{i+1:02d}.ogg"
                    p = os.path.join(d, fname); write_ogg(x, p)
                    rel = f"{rel_root}/{cat}/{group}/{fname}"
                    with open(p + ".meta", "w") as f: f.write(META.format(guid=stable_guid(rel), load=2 if is_bed else 1))
                    print(f"{cat}/{group}/{fname}  {len(x)/SR:5.1f}s")
            with open(d + ".meta", "w") as f: f.write(FOLDER_META.format(guid=stable_guid(f"{rel_root}/{cat}/{group}")))
        with open(os.path.join(out_root, cat) + ".meta", "w") as f: f.write(FOLDER_META.format(guid=stable_guid(f"{rel_root}/{cat}")))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "LocalizedSounds", sys.argv[2:] or None)
