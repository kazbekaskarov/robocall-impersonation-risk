"""Audio loading, preprocessing and frozen self-supervised speech embeddings.

Each recording is split into fixed-length overlapping windows. For every window the
frozen encoder (WavLM-Base+ by default) produces hidden states for all transformer
layers; we mean-pool over time and keep *every layer*, so the downstream head can
learn its own layer weighting (a learnable scalar mix), and keep *every window*, so
the head can learn an attention-based aggregation from segment to recording level.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from tqdm import tqdm

TARGET_SR = 16_000


@dataclass
class AudioConfig:
    model_name: str = "microsoft/wavlm-base-plus"
    window_s: float = 10.0
    hop_s: float = 5.0          # 50 % overlap
    max_windows: int = 24       # caps very long calls at ~2 min of coverage
    min_window_s: float = 1.0   # trailing fragments shorter than this are dropped


def load_audio(path: Path) -> tuple[np.ndarray, int, int]:
    """Load a WAV file as mono float32 at 16 kHz.

    Returns (waveform, original_sr, original_channels). Raises on unreadable files.
    """
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    channels = wav.shape[1]
    wav = wav.mean(axis=1)  # mono
    if sr != TARGET_SR:
        g = np.gcd(sr, TARGET_SR)
        wav = resample_poly(wav, TARGET_SR // g, sr // g).astype("float32")
    return wav, sr, channels


def normalize_amplitude(wav: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Zero-mean, unit-variance normalisation (the input convention of WavLM/wav2vec2)."""
    wav = wav - wav.mean()
    return wav / (wav.std() + eps)


def window_starts(n_samples: int, cfg: AudioConfig) -> list[int]:
    win, hop = int(cfg.window_s * TARGET_SR), int(cfg.hop_s * TARGET_SR)
    if n_samples <= win:
        return [0]
    starts = list(range(0, n_samples - int(cfg.min_window_s * TARGET_SR), hop))
    if len(starts) > cfg.max_windows:
        # spread the budget uniformly over the whole call instead of truncating the end
        idx = np.linspace(0, len(starts) - 1, cfg.max_windows).round().astype(int)
        starts = [starts[i] for i in idx]
    return starts


def acoustic_descriptors(wav: np.ndarray) -> dict[str, float]:
    """Cheap, interpretable acoustic statistics used for error analysis / explainability."""
    import librosa

    frame = 400  # 25 ms
    hop = 160    # 10 ms
    rms = librosa.feature.rms(y=wav, frame_length=frame, hop_length=hop)[0]
    rms_db = 20 * np.log10(rms + 1e-8)
    thr = np.percentile(rms_db, 95) - 35  # energy-based voice-activity threshold
    active = rms_db > thr
    noise_floor = np.percentile(rms_db, 10)
    speech_level = np.percentile(rms_db, 90)
    zcr = librosa.feature.zero_crossing_rate(wav, frame_length=frame, hop_length=hop)[0]
    centroid = librosa.feature.spectral_centroid(y=wav, sr=TARGET_SR, n_fft=512, hop_length=hop)[0]
    flatness = librosa.feature.spectral_flatness(y=wav, n_fft=512, hop_length=hop)[0]
    return {
        "speech_ratio": float(active.mean()),
        "snr_proxy_db": float(speech_level - noise_floor),
        "rms_db_mean": float(rms_db.mean()),
        "zcr_mean": float(zcr.mean()),
        "spectral_centroid_mean": float(centroid.mean()),
        "spectral_flatness_mean": float(flatness.mean()),
        "clipping_ratio": float((np.abs(wav) > 0.999).mean()),
    }


@torch.no_grad()
def extract_audio_embeddings(paths: list[Path], cfg: AudioConfig, device: str = "cuda",
                             batch_windows: int = 4) -> list[np.ndarray]:
    """Return, per recording, an array [n_windows, n_layers, hidden] (float16)."""
    from transformers import AutoModel

    # fp32 inference: in fp16 WavLM's hidden states overflow and produce NaNs
    model = AutoModel.from_pretrained(cfg.model_name).to(device).eval()
    win = int(cfg.window_s * TARGET_SR)
    out: list[np.ndarray] = []
    for p in tqdm(paths, desc="audio embeddings"):
        wav, _, _ = load_audio(p)
        wav = normalize_amplitude(wav)
        segs = []
        for s in window_starts(len(wav), cfg):
            seg = wav[s:s + win]
            segs.append(normalize_amplitude(seg) if len(seg) > 1 else seg)
        feats = []
        for i in range(0, len(segs), batch_windows):
            chunk = segs[i:i + batch_windows]
            lens = [len(c) for c in chunk]
            L = max(lens)
            x = np.zeros((len(chunk), L), dtype="float32")
            mask = np.zeros((len(chunk), L), dtype="int64")
            for j, c in enumerate(chunk):
                x[j, :len(c)] = c
                mask[j, :len(c)] = 1
            xt = torch.from_numpy(x).to(device)
            mt = torch.from_numpy(mask).to(device)
            hs = model(xt, attention_mask=mt, output_hidden_states=True).hidden_states
            hs = torch.stack(hs, dim=1)  # [B, n_layers, T, H]
            # frame-level mask from sample-level lengths
            T = hs.shape[2]
            flen = torch.tensor([max(1, int(round(l / L * T))) for l in lens], device=device)
            fmask = (torch.arange(T, device=device)[None, :] < flen[:, None]).to(hs.dtype)
            pooled = (hs * fmask[:, None, :, None]).sum(2) / fmask.sum(1)[:, None, None]
            pooled = pooled.float().cpu().numpy()
            if not np.isfinite(pooled).all() or np.abs(pooled).max() > 6e4:
                raise FloatingPointError(f"non-finite or fp16-overflowing embedding for {p}")
            feats.append(pooled.astype("float16"))  # storage only
        out.append(np.concatenate(feats, axis=0))
    return out
