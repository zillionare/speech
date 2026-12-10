"""生成“量化好声音 · 周周耳目新”品牌 spot。

默认产出 6 秒版（Eve / Elyn.normal 声线），也支持 8 秒版与 Aaron 声线。

流程：
1. 复用 outputs/slogan_jingle/raw/ 下已合成的两句口号（eve_*.wav / phrase_*.wav）。
2. 人声做广告读腔处理：轻微降调、放慢、低切/临场感 EQ、压缩；女声额外去齿音。
   6 秒 Eve 版再把两句按“量化|好|声音 / 这里|遇|知音”的词块重排到同一节奏模板
   （0.320 / 0.165 / 0.515 s），并给“好 / 遇”所在块 +2.5 dB 重音。
3. numpy/scipy 程序化编曲：C 小调，120 BPM；pad/bass/pluck/pulse/riser/品牌落点。
4. 合成 IR 混响 + Haas 延迟制造空间感（--space 整体缩放，--voice-space 只缩放人声），
   按人声包络给音乐 duck。
5. 输出 48k 24-bit WAV、器乐版、320k MP3 与 -14 LUFS 母带。

用法：
    .venv/bin/python scripts/make_slogan_jingle.py                 # 6s / Eve / 空间 50%+人声再降 20%
    .venv/bin/python scripts/make_slogan_jingle.py --voice-space 1.0
    .venv/bin/python scripts/make_slogan_jingle.py --duration 8
    .venv/bin/python scripts/make_slogan_jingle.py --voice aaron --duration 8
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "slogan_jingle"
RAW_DIR = OUT_DIR / "raw"
SR = 48000
BPM = 120.0
BEAT = 60.0 / BPM
BAR = BEAT * 4


# ─────────────────────────── 声线配方 ───────────────────────────
# rate：22050 Hz 素材的 asetrate 目标，用于降调（同时会轻微拉长）；
# tempo：atempo，进一步放慢，营造广告读腔的松弛感。
VOICE_RECIPES: dict[str, dict] = {
    "eve": {
        "label": "Eve / Elyn.normal",
        "raw": ("eve_a.wav", "eve_b_zheli.wav"),
        "align": True,  # 6 秒版：两句按词块节奏重排
        "rate": 21433,  # 22050 * 2^(-0.5/12)：降半个半音，保留女声质感
        "tempo": 0.93,
        "eq": (
            "highpass=f=90",
            "bass=g=1.2:f=150:w=0.35",
            "equalizer=f=330:width_type=o:width=1.1:g=-1.2",
            "equalizer=f=3200:width_type=o:width=1.2:g=2.0",
            "equalizer=f=7200:width_type=o:width=2.2:g=-2.5",
            "treble=g=-1.0:f=10000",
            "acompressor=threshold=-20dB:ratio=2.5:attack=10:release=160:makeup=2.0",
        ),
    },
    "aaron": {
        "label": "Aaron.normal",
        "raw": ("phrase_a.wav", "phrase_b.wav"),
        "align": False,  # 8 秒版保持原始读法（素材长度与 6 秒模板不匹配）
        "rate": 20813,  # 降 1 个半音
        "tempo": 0.94,
        "eq": (
            "highpass=f=85",
            "bass=g=2.2:f=150:w=0.35",
            "equalizer=f=320:width_type=o:width=1.1:g=-1.5",
            "equalizer=f=3200:width_type=o:width=1.2:g=2.2",
            "treble=g=0.7:f=9000",
            "acompressor=threshold=-18dB:ratio=3:attack=8:release=140:makeup=2.5",
        ),
    },
}


# ─────────────────────────── 版式 ───────────────────────────
@dataclass(frozen=True)
class Spot:
    duration: float
    voice_a_at: float
    voice_b_at: float
    final_hit_at: float
    space: float = 0.5

    @property
    def bars(self) -> int:
        return int(round(self.duration / BAR))

    @property
    def prefix(self) -> str:
        return f"quantide_slogan_{int(round(self.duration))}s"


LAYOUTS: dict[float, dict] = {
    # 6s：3 小节。两句落在拍点上，品牌落点在第 3 小节第 3 拍。
    6.0: dict(voice_a_at=1.0, voice_b_at=2.75, final_hit_at=5.0),
    # 8s：4 小节，落点在第 4 小节正拍。
    8.0: dict(voice_a_at=1.0, voice_b_at=3.05, final_hit_at=6.0),
}

CHORDS = {
    "cm9": [65.41, 98.00, 116.54, 146.83, 155.56],
    "abmaj7": [51.91, 103.83, 130.81, 155.56, 196.00],
    "fm9": [87.31, 103.83, 130.81, 155.56, 196.00],
    "cm_add9": [65.41, 98.00, 130.81, 155.56, 293.66, 392.00],
}

# 两句口号的“词块”边界（秒，直接在 AD 处理后的 48k 素材上测得；
# 原始 22050 素材要 ×1.106 才是这里的坐标）。
# 量化 | 好 | 声音   /   这里 | 遇 | 知音
ALIGN_BOUNDS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    # A：0.335 = “好”的清辅音 h 起点；0.505 = “声”的 sh 摩擦起点。
    # B：0.305 = “里”[i] 到“遇”[y] 的 F2 转折；0.420 = “知”的塞音成阻前的静默。
    "eve": ((0.335, 0.505), (0.305, 0.420)),
}
# 共用节奏模板（秒）：前两字 | 重音字 | 后两字，总长 1.00 s。
# 取 A 的自然比例做基准（A 几乎不用变速），B 的“遇”被拉长到与“好”等长，
# 于是两组词块逐块同长，且“好 / 遇”都落在 0.320–0.485 的重音窗里。
RHYTHM_TEMPLATE = (0.32, 0.165, 0.515)


def db_to_lin(db: float) -> float:
    return 10 ** (db / 20)


def rms_db(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0
    return 20 * np.log10(max(rms, 1e-9))


def normalize_rms(x: np.ndarray, target_db: float) -> np.ndarray:
    gain = db_to_lin(target_db - rms_db(x))
    return x * gain


def peak_normalize(x: np.ndarray, target: float = 0.95) -> np.ndarray:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return x * (target / peak) if peak > 0 else x


def load_mono(path: Path, sr: int = SR) -> np.ndarray:
    data, native = sf.read(path, always_2d=True, dtype="float64")
    mono = data.mean(axis=1)
    if native != sr:
        from math import gcd

        g = gcd(native, sr)
        mono = signal.resample_poly(mono, sr // g, native // g)
    return mono


def trim_silence(x: np.ndarray, sr: int = SR, threshold_db: float = -42.0,
                 pre_ms: float = 60.0, post_ms: float = 180.0) -> np.ndarray:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak <= 0:
        return x
    threshold = peak * db_to_lin(threshold_db)
    idx = np.where(np.abs(x) > threshold)[0]
    if idx.size == 0:
        return x
    start = max(0, idx[0] - int(pre_ms * sr / 1000))
    end = min(len(x), idx[-1] + int(post_ms * sr / 1000))
    return x[start:end]


def lowpass(x: np.ndarray, cutoff: float, sr: int = SR, order: int = 4) -> np.ndarray:
    sos = signal.butter(order, cutoff / (sr / 2), btype="low", output="sos")
    return signal.sosfilt(sos, x)


def highpass(x: np.ndarray, cutoff: float, sr: int = SR, order: int = 4) -> np.ndarray:
    sos = signal.butter(order, cutoff / (sr / 2), btype="high", output="sos")
    return signal.sosfilt(sos, x)


def bandpass(x: np.ndarray, low: float, high: float, sr: int = SR, order: int = 2) -> np.ndarray:
    sos = signal.butter(order, [low / (sr / 2), high / (sr / 2)], btype="band", output="sos")
    return signal.sosfilt(sos, x)


def pan_mono(x: np.ndarray, pan: float) -> np.ndarray:
    """Equal-power pan, pan in [-1, 1]."""
    angle = (pan + 1) * np.pi / 4
    return np.stack([x * np.cos(angle), x * np.sin(angle)], axis=1)


def place(dst: np.ndarray, src: np.ndarray, at_sec: float, gain: float = 1.0) -> None:
    start = int(round(at_sec * SR))
    if src.ndim == 1:
        src = np.stack([src, src], axis=1)
    end = min(len(dst), start + len(src))
    if end <= start:
        return
    dst[start:end] += src[: end - start] * gain


def adsr(n: int, attack: float, decay: float, sustain: float, release: float,
         sr: int = SR) -> np.ndarray:
    """Sample-accurate linear ADSR; times in seconds."""
    a = max(1, int(attack * sr))
    d = max(1, int(decay * sr))
    r = max(1, int(release * sr))
    env = np.ones(n) * sustain
    if a > 0:
        env[: min(n, a)] = np.linspace(0, 1, min(n, a), endpoint=False)
    if d > 0:
        start = min(n, a)
        end = min(n, a + d)
        if end > start:
            env[start:end] = np.linspace(1, sustain, end - start, endpoint=False)
    if r > 0:
        start = max(0, n - r)
        env[start:] *= np.linspace(1, 0, n - start)
    return env


def additive(freq: float, n: int, detune: float = 0.0, harmonics: int = 8,
             rng: np.random.Generator | None = None) -> np.ndarray:
    t = np.arange(n) / SR
    wave = np.zeros(n)
    rng = rng or np.random.default_rng(0)
    for h in range(1, harmonics + 1):
        phase = rng.uniform(0, 2 * np.pi)
        wave += (1.0 / h) * np.sin(2 * np.pi * freq * (1 + detune) * h * t + phase)
    return wave


def pad_chord(freqs: list[float], dur: float, gain: float,
              attack: float = 0.55, release: float = 1.1,
              rng: np.random.Generator | None = None) -> np.ndarray:
    n = int(dur * SR)
    left = np.zeros(n)
    right = np.zeros(n)
    for i, f in enumerate(freqs):
        detune = 0.0025 + 0.0015 * i
        a = additive(f, n, detune=detune, harmonics=7, rng=rng)
        b = additive(f, n, detune=-detune, harmonics=7, rng=rng)
        a = lowpass(a, 2400)
        b = lowpass(b, 2400)
        left += a
        right += b
    env = adsr(n, attack, 0.2, 0.85, release)
    # 轻微的合唱式宽度：左右各加一个短延迟
    left = left + 0.25 * np.concatenate([np.zeros(int(0.011 * SR)), right])[:n]
    right = right + 0.25 * np.concatenate([np.zeros(int(0.017 * SR)), left])[:n]
    stereo = np.stack([left, right], axis=1) * env[:, None]
    return stereo * gain / max(1, len(freqs))


def pluck(freq: float, dur: float = 0.45, gain: float = 1.0,
          rng: np.random.Generator | None = None) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    rng = rng or np.random.default_rng(1)
    body = np.sin(2 * np.pi * freq * t + rng.uniform(0, 6.28)) * np.exp(-5.5 * t)
    bell = 0.35 * np.sin(2 * np.pi * freq * 2.01 * t) * np.exp(-11 * t)
    click = 0.08 * rng.standard_normal(n) * np.exp(-90 * t)
    x = (body + bell + click) * adsr(n, 0.004, 0.0, 1.0, 0.12)
    return lowpass(x, 8500) * gain


def kick(dur: float = 0.55, gain: float = 1.0) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = 110 * np.exp(-22 * t) + 42
    phase = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-6.5 * t)
    click = 0.25 * np.random.default_rng(3).standard_normal(n) * np.exp(-80 * t)
    return np.tanh((body + click) * 1.4) * gain


def hat(dur: float = 0.09, gain: float = 1.0, seed: int = 4) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = np.random.default_rng(seed).standard_normal(n)
    x = highpass(x, 7500)
    return x * np.exp(-55 * t) * gain


def sub_boom(freq: float = 55.0, dur: float = 1.2, gain: float = 1.0) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = freq * (1 + 0.6 * np.exp(-8 * t))
    phase = 2 * np.pi * np.cumsum(f) / SR
    env = adsr(n, 0.008, 0.0, 0.9, 0.6) * np.exp(-1.6 * t)
    return np.sin(phase) * env * gain


def noise_riser(dur: float = 1.5, gain: float = 1.0, seed: int = 9) -> np.ndarray:
    n = int(dur * SR)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n)
    # 三段带通交叉淡化，近似上扫
    low = bandpass(noise, 300, 900)
    mid = bandpass(noise, 900, 2600)
    high = bandpass(noise, 2600, 8000)
    t = np.arange(n) / n
    x = low * np.clip(1 - 2 * t, 0, 1) + mid * np.clip(1 - np.abs(t - 0.5) * 2, 0, 1) + high * np.clip(2 * t - 1, 0, 1)
    sweep = np.sin(2 * np.pi * np.cumsum(np.linspace(260, 820, n)) / SR)
    env = t ** 2.2
    return (x * 0.8 + sweep * 0.15) * env * gain


def crash(dur: float = 2.0, gain: float = 1.0, seed: int = 11) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = np.random.default_rng(seed).standard_normal(n)
    x = highpass(x, 5000)
    return x * np.exp(-2.6 * t) * gain


def make_ir(dur: float = 2.4, decay: float = 2.9, predelay: float = 0.02,
            seed: int = 17) -> np.ndarray:
    """Synthetic stereo hall IR: decorrelated noise + sparse early reflections."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    ir = np.zeros((n, 2))
    for ch in range(2):
        noise = lowpass(rng.standard_normal(n), 6500)
        ir[:, ch] = noise * np.exp(-decay * t)
        for delay, g in ((0.011, 0.55), (0.019, 0.4), (0.031, 0.3), (0.047, 0.22)):
            idx = int((predelay + delay) * SR)
            if idx < n:
                ir[idx, ch] += g * (1 if ch == 0 else -1)
    ir[: int(predelay * SR)] = 0
    # 能量归一化：噪声 IR 的峰值不代表增益，必须让 sum(ir^2) ≈ 1，
    # 否则卷积会把干声放大约 20 dB，整段变成混响噪声。
    for ch in range(2):
        energy = np.sqrt(np.sum(ir[:, ch] ** 2))
        if energy > 0:
            ir[:, ch] /= energy
    return ir


def convolve_stereo(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    wet = np.zeros((len(x) + len(ir) - 1, 2))
    for ch in range(2):
        wet[:, ch] = signal.fftconvolve(x[:, ch], ir[:, ch])
    return wet[: len(x)]


def voice_chain(src: Path, dst: Path, recipe: dict) -> None:
    """广告读腔：轻微降调 + 放慢 + EQ + 压缩。"""
    chain = ",".join((f"asetrate={recipe['rate']}", f"aresample={SR}",
                      f"atempo={recipe['tempo']}", *recipe["eq"]))
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
        "-af", chain, "-ac", "1", "-ar", str(SR), str(dst),
    ], check=True)


def stretch_chunk(x: np.ndarray, target_n: int) -> np.ndarray:
    """保音高把一小段拉伸/压缩到 target_n 个采样（ffmpeg atempo + 精确对齐）。"""
    ratio = target_n / max(1, len(x))
    if abs(ratio - 1.0) < 0.02:
        y = x
    else:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "in.wav"
            dst = Path(td) / "out.wav"
            sf.write(src, x, SR, subtype="PCM_24")
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                "-af", f"atempo={1 / ratio:.6f}", "-ac", "1", "-ar", str(SR), str(dst),
            ], check=True)
            y, _ = sf.read(dst, always_2d=True)
            y = y.mean(axis=1)
    if len(y) > target_n:
        y = y[:target_n]
    elif len(y) < target_n:
        y = np.concatenate([y, np.zeros(target_n - len(y))])
    return y


def align_line(x: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    """把一句口号按“词块”重排到公共节奏模板。

    bounds 是 量化|好 与 好|声音 的切点。切点落在能量谷，交叉淡化 8 ms 几乎听不见。
    """
    if not (0 < bounds[0] < bounds[1] < len(x) / SR):
        # 兜底：素材长度变了，就按比例切
        dur = len(x) / SR
        bounds = (dur * 0.34, dur * 0.54)
    idx = [0, int(bounds[0] * SR), int(bounds[1] * SR), len(x)]
    chunks = [x[idx[i]:idx[i + 1]] for i in range(3)]
    target = [int(t * SR) for t in RHYTHM_TEMPLATE]
    warped = [stretch_chunk(c, n) for c, n in zip(chunks, target)]

    out = warped[0]
    n = int(0.008 * SR)
    fade = np.linspace(0, 1, n) ** 0.5
    for c in warped[1:]:
        out = np.concatenate([out[:-n], out[-n:] * (1 - fade) + c[:n] * fade, c[n:]])
    total = sum(target)
    if len(out) > total:
        out = out[:total]
    elif len(out) < total:
        out = np.concatenate([out, np.zeros(total - len(out))])
    return out


def accent_gain(x: np.ndarray, start: float, end: float, gain_db: float,
                ramp: float = 0.025) -> np.ndarray:
    """给重音词块加一点电平，ramp 内平滑过渡，避免“压一下”的突兀感。"""
    env = np.ones(len(x))
    a = max(0, int(start * SR))
    b = min(len(x), int(end * SR))
    r = max(1, int(ramp * SR))
    g = db_to_lin(gain_db)
    env[a:b] = g
    lo = max(0, a - r)
    env[lo:a] = np.linspace(1, g, a - lo, endpoint=False)
    hi = min(len(x), b + r)
    env[b:hi] = np.linspace(g, 1, hi - b, endpoint=False)
    return x * env


def build_music(spot: Spot, voice_b_end: float) -> np.ndarray:
    """返回 6/8 秒立体声编曲。"""
    rng = np.random.default_rng(20261024)
    total = int(spot.duration * SR)
    music = np.zeros((total, 2))

    # ── 和声铺底：Cm9 | Abmaj7 | Fm9，每小节 2s ──
    for bar_index, key in enumerate(("cm9", "abmaj7", "fm9")):
        at = bar_index * BAR
        if at >= spot.final_hit_at:
            break
        freqs = CHORDS[key]
        pad = pad_chord(freqs, min(BAR + 0.6, spot.duration - at),
                        gain=db_to_lin(-20.0), attack=0.9, release=1.2, rng=rng)
        place(music, pad, at, 1.0)

        # 贝斯：落在人声之下，最后一小节只铺到品牌落点
        bass_dur = min(BAR, spot.final_hit_at - at)
        nb = int(bass_dur * SR)
        if nb > 0:
            t = np.arange(nb) / SR
            bass = (np.sin(2 * np.pi * freqs[0] * t)
                    + 0.4 * np.sin(4 * np.pi * freqs[0] * t))
            bass *= adsr(nb, 0.05, 0.25, 0.75, 0.5)
            place(music, np.stack([bass, bass], axis=1), at, db_to_lin(-20.0))

    # ── 品牌落点和弦：短起音 + 长尾 ──
    hit = spot.final_hit_at
    tail = spot.duration - hit
    pad = pad_chord(
        CHORDS["cm_add9"], tail + 0.4,
        gain=db_to_lin(-14.0), attack=0.02, release=min(2.0, tail * 1.1), rng=rng,
    )
    place(music, pad, hit, 1.0)

    # ── 拨弦琶音：前两小节铺底，第 3 小节上行到落点 ──
    arps = [
        [261.63, 311.13, 392.00, 466.16],  # C4 Eb4 G4 Bb4
        [207.65, 261.63, 311.13, 392.00],  # Ab3 C4 Eb4 G4
        [349.23, 415.30, 523.25, 622.25],  # F4 Ab4 C5 Eb5
    ]
    for bar_index, notes in enumerate(arps):
        bar_at = bar_index * BAR
        if bar_at >= hit:
            break
        for step in range(8):
            at = bar_at + step * BEAT / 2
            if at >= hit:
                break
            note = notes[(step if bar_index < 2 else 7 - step) % len(notes)]
            amp = db_to_lin(-26.0 if bar_index < 2 else -20.0)
            p = pluck(note, 0.5, amp, rng=rng)
            place(music, pan_mono(p, -0.45 if step % 2 == 0 else 0.45), at, 1.0)

    # ── 商业片常见的心跳/脉冲：品牌落点前收住 ──
    for beat_index in range(int(round(hit / BEAT))):
        at = beat_index * BEAT
        strong = beat_index % 4 in (0, 2)
        k = kick(0.45, db_to_lin(-18.0 if strong else -24.0))
        place(music, np.stack([k, k], axis=1), at, 1.0)
        if beat_index % 2 == 1:
            h = hat(0.08, db_to_lin(-32.0), seed=100 + beat_index)
            place(music, pan_mono(h, 0.30), at + 0.10, 1.0)

    # ── 开场 sub boom 与品牌落点 ──
    place(music, np.stack([sub_boom(58, 1.4, db_to_lin(-15.0))] * 2, axis=1), 0.0, 1.0)
    place(music, np.stack([sub_boom(52, min(2.0, tail + 0.4), db_to_lin(-10.0))] * 2, axis=1), hit, 1.0)
    c = crash(min(2.0, tail + 0.5), db_to_lin(-16.0))
    place(music, pan_mono(c, -0.2), hit, 1.0)
    place(music, pan_mono(c, 0.2), hit, db_to_lin(-2.0))

    # ── 上扬噪声，推进到品牌落点 ──
    riser_start = max(hit - 0.9, voice_b_end - 0.2)
    place(music, pan_mono(noise_riser(hit - riser_start, db_to_lin(-15.0)), -0.1),
          riser_start, 1.0)

    # ── 落点后的高音钟琴，制造“空间里的余韵” ──
    offsets = (0.0, 0.12, 0.26, 0.42) if tail <= 1.4 else (0.0, 0.14, 0.30, 0.48)
    shimmer_notes = list(zip((1046.50, 1244.51, 1567.98, 2093.00), offsets))
    for f, offset in shimmer_notes:
        if offset >= tail:
            continue
        p = pluck(f, min(1.6, tail - offset + 0.3), db_to_lin(-30.0), rng=rng)
        p = lowpass(p, 9000)
        place(music, pan_mono(p, -0.5 + 0.33 * (offset / max(offsets[-1], 1e-6))),
              hit + offset, 1.0)

    # 音乐在整段做轻微高通，避免与 sub 打架
    music[:, 0] = highpass(music[:, 0], 38)
    music[:, 1] = highpass(music[:, 1], 38)
    return music


def duck_music(music: np.ndarray, voice: np.ndarray, depth_db: float = 4.8) -> np.ndarray:
    """按人声包络平滑压低音乐；attack ~30ms，release ~350ms。"""
    block = int(0.01 * SR)
    n = len(voice)
    env = np.zeros(n // block + 1)
    for i in range(len(env)):
        chunk = voice[i * block:(i + 1) * block, 0]
        env[i] = np.sqrt(np.mean(chunk ** 2)) if chunk.size else 0.0
    thr = db_to_lin(-55.0)
    env = (env > thr).astype(float)
    # 一阶平滑：快起慢落
    attack = np.exp(-1.0 / (0.03 / 0.01))
    release = np.exp(-1.0 / (0.35 / 0.01))
    smooth = np.zeros_like(env)
    for i in range(1, len(env)):
        coeff = attack if env[i] > smooth[i - 1] else release
        smooth[i] = coeff * smooth[i - 1] + (1 - coeff) * env[i]
    smooth = np.interp(np.arange(n), np.arange(len(env)) * block, smooth)[:n]
    gain = db_to_lin(-depth_db * smooth)
    return music * gain[:, None]


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 slogan 品牌 spot")
    parser.add_argument("--duration", type=float, default=6.0, choices=sorted(LAYOUTS),
                        help="成片时长（6 或 8 秒）")
    parser.add_argument("--voice", default="eve", choices=sorted(VOICE_RECIPES))
    parser.add_argument("--space", type=float, default=0.5,
                        help="混响/Haas 强度缩放，1.0 为原始强度，0.5 = 收弱 6 dB")
    parser.add_argument("--voice-space", type=float, default=0.8,
                        help="只对人声再叠加的空间缩放，默认 0.8 = 在人声上再降 20%%")
    parser.add_argument("--accent-db", type=float, default=2.5,
                        help="重音词块（好 / 遇）的增益，默认 +2.5 dB")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    spot = Spot(duration=args.duration, space=args.space, **LAYOUTS[args.duration])
    recipe = VOICE_RECIPES[args.voice]
    raw_a, raw_b = (RAW_DIR / name for name in recipe["raw"])
    if not raw_a.exists() or not raw_b.exists():
        print(f"缺少 {raw_a.name} 或 {raw_b.name}，请先合成口号。", file=sys.stderr)
        raise SystemExit(1)

    proc_a = RAW_DIR / f"{args.voice}_a_ad.wav"
    proc_b = RAW_DIR / f"{args.voice}_b_ad.wav"
    voice_chain(raw_a, proc_a, recipe)
    voice_chain(raw_b, proc_b, recipe)

    a = normalize_rms(trim_silence(load_mono(proc_a)), -18.0)
    b = normalize_rms(trim_silence(load_mono(proc_b)), -18.0)

    if recipe.get("align"):
        # 两句按同一节奏模板重排：量化|好|声音 与 这里|遇|知音 逐块等长，
        # 再把重音块（好 / 遇）抬 2.5 dB，让它成为句中的重点。
        bounds_a, bounds_b = ALIGN_BOUNDS[args.voice]
        a = normalize_rms(align_line(a, bounds_a), -18.0)
        b = normalize_rms(align_line(b, bounds_b), -18.0)
        accent_start = RHYTHM_TEMPLATE[0]
        accent_end = RHYTHM_TEMPLATE[0] + RHYTHM_TEMPLATE[1]
        a = accent_gain(a, accent_start, accent_end, args.accent_db)
        b = accent_gain(b, accent_start, accent_end, args.accent_db)
        print(f"rhythm {RHYTHM_TEMPLATE}, accent {accent_start:.3f}-{accent_end:.3f}s "
              f"{args.accent_db:+.1f} dB")
    print(f"voice {recipe['label']}: A {len(a)/SR:.3f}s, B {len(b)/SR:.3f}s")

    # 两句之间留约 0.55s 的戏剧停顿。
    voice_a_at = spot.voice_a_at
    voice_b_at = max(spot.voice_b_at, voice_a_at + len(a) / SR + 0.55)
    voice_b_end = voice_b_at + len(b) / SR
    print(f"spot {spot.duration:.1f}s / {spot.bars} bars / space {spot.space:.2f}")
    print(f"placement A {voice_a_at:.2f}s, B {voice_b_at:.2f}s, "
          f"voice end {voice_b_end:.2f}s, hit {spot.final_hit_at:.2f}s")
    if voice_b_end > spot.final_hit_at:
        print("警告：第二句越过品牌落点，考虑更快的读法或更长版本。", file=sys.stderr)

    voice_bus = np.zeros((int(spot.duration * SR), 2))
    place(voice_bus, np.stack([a, a], axis=1), voice_a_at, 1.0)
    place(voice_bus, np.stack([b, b], axis=1), voice_b_at, db_to_lin(0.4))

    music = build_music(spot, voice_b_end)

    # 贴合度：整体音乐电平压到人声下方（只按有声区间的 RMS 计算增益）。
    active = music[np.abs(music).sum(axis=1) > 0]
    if active.size:
        music = music * db_to_lin(-23.0 - rms_db(active))

    # 空间感：人声混响 + 全曲高切 send；--space 统一缩放（50% ≈ -6 dB），
    # --voice-space 只作用于人声（wet + Haas），默认再降 20%。
    space = max(0.0, args.space)
    space_db = 20 * np.log10(space) if space > 0 else -120.0
    voice_space = max(0.0, args.voice_space)
    voice_space_db = 20 * np.log10(space * voice_space) if space * voice_space > 0 else -120.0
    print(f"space: global {space_db:+.1f} dB, voice {voice_space_db:+.1f} dB")
    ir = make_ir(2.4, 2.9, 0.02)
    voice_dry = voice_bus.copy()
    voice_wet = convolve_stereo(voice_bus, ir)
    voice_wet[:, 0] = highpass(voice_wet[:, 0], 180)
    voice_wet[:, 1] = highpass(voice_wet[:, 1], 180)
    voice_bus = voice_bus + voice_wet * db_to_lin(-13.0 + voice_space_db)
    # 轻微立体声延迟（Haas），让人声不干。
    delay_l = int(0.011 * SR)
    delay_r = int(0.017 * SR)
    voice_bus[delay_l:, 0] += voice_bus[:-delay_l, 1] * db_to_lin(-20.0 + voice_space_db)
    voice_bus[delay_r:, 1] += voice_bus[:-delay_r, 0] * db_to_lin(-22.0 + voice_space_db)

    # duck 只看干声：混响尾音不应把音乐按住，否则句子间会整段塌下去。
    music_ducked = duck_music(music, voice_dry)

    mix = voice_bus + music_ducked
    # 全曲空间 send：只把中高频送进混响，保持低频紧实。
    send = mix.copy()
    send[:, 0] = highpass(send[:, 0], 260)
    send[:, 1] = highpass(send[:, 1], 260)
    wet = convolve_stereo(send, ir)
    mix = mix + wet * db_to_lin(-18.0 + space_db)

    # 收尾：首尾淡入淡出 + 仅在高电平时才介入的柔性限幅。
    fade_in = int(0.03 * SR)
    fade_out = int(0.2 * SR)
    mix[:fade_in] *= np.linspace(0, 1, fade_in)[:, None]
    mix[-fade_out:] *= np.linspace(1, 0, fade_out)[:, None]
    peak = float(np.max(np.abs(mix)))
    if peak > 0.98:
        mix = np.tanh(mix * 1.05) / 1.05
        peak = float(np.max(np.abs(mix)))
    if peak > 0:
        mix *= 0.89 / peak

    prefix = spot.prefix
    wav_path = OUT_DIR / f"{prefix}.wav"
    sf.write(wav_path, mix, SR, subtype="PCM_24")
    print("wrote", wav_path)

    # 器乐版：同一空间 send，不含人声。
    inst = music.copy()
    inst_send = inst.copy()
    inst_send[:, 0] = highpass(inst_send[:, 0], 260)
    inst_send[:, 1] = highpass(inst_send[:, 1], 260)
    inst = inst + convolve_stereo(inst_send, ir) * db_to_lin(-18.0 + space_db)
    inst_path = OUT_DIR / f"{prefix}_instrumental.wav"
    sf.write(inst_path, peak_normalize(inst, 0.89), SR, subtype="PCM_24")
    print("wrote", inst_path)

    mp3_path = OUT_DIR / f"{prefix}.mp3"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path),
        "-af", "loudnorm=I=-14:TP=-1.2:LRA=8,volume=0.4dB",
        "-ar", "48000", "-codec:a", "libmp3lame", "-b:a", "320k", str(mp3_path),
    ], check=True)
    print("wrote", mp3_path)

    # 母带 WAV 也做一次响度归一，方便直接投放。
    master_path = OUT_DIR / f"{prefix}_master.wav"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path),
        "-af", "loudnorm=I=-14:TP=-1.2:LRA=8,volume=0.4dB",
        "-ar", "48000", "-c:a", "pcm_s24le", str(master_path),
    ], check=True)
    print("wrote", master_path)


if __name__ == "__main__":
    main()
