"""
Atemerkennung mit Respiro-en (seit 0.26.0).

Respiro-en: "Frame-Wise Breath Detection with Self-Training" (Interspeech 2024,
DongYANG), MIT-Lizenz, https://github.com/ydqmkkx/respiro-en
Copyright (c) 2024 DongYANG. Die Netzwerk-Definition unten (DetectionNet und
Feature-Extraktor) ist eine leicht gekürzte Übernahme des Originals
(modules.py) — ohne die intervaltree-Abhängigkeit; die Gewichte
(respiro-en.pt, 35 MB) werden beim ersten Gebrauch nach models/ geladen.

Warum: Pegel allein trennt Atem nicht von Sprache (Praxistest 0.25.0: rund
2/3 der Atemzüge lagen über der Pausenschwelle). Respiro erkennt Atem anhand
seiner Klangmerkmale (Frame für Frame, 10 ms). Test an deinem Material (6 min):
51 Atemzüge, CPU ~8 s, deckt sich zu 97 % mit audiorinse.com (nutzt dasselbe
Modell).

Läuft bewusst auf der CPU: nur Sekunden Rechenzeit, und die GPU bleibt für
whisperX/Demucs frei.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from modules import settings

MODEL_PATH = config.BASE_DIR / "models" / "respiro-en.pt"
MODEL_SHA256 = "1f4a9b96f96645c480bf0e07b1e18cd68878ac0b4bb5dc920ad93f9b17df858a"
MODEL_URLS = [
    "https://github.com/ydqmkkx/respiro-en/raw/main/respiro-en.pt",
    "https://huggingface.co/ydqmkkx/respiro-en/resolve/main/respiro-en.pt",
]
_SR = 16000
_HOP = 160  # 10 ms
_CHUNK_S = 30
_OVERLAP_S = 1

_model = None


# --------------------------------------------------------------------------
# Modell (aus dem Original übernommen, MIT-Lizenz)
# --------------------------------------------------------------------------
def _zcr_extractor(wav, win_length, hop_length):
    pad_length = win_length // 2
    wav = np.pad(wav, (pad_length, pad_length), "constant")
    num_frames = 1 + (wav.shape[0] - win_length) // hop_length
    sgn = np.sign(wav)
    d = np.abs(np.diff(sgn))
    zcrs = np.zeros(num_frames, dtype=np.float32)
    for i in range(num_frames):
        s = i * hop_length
        zcrs[i] = d[s:s + win_length - 1].sum() * 0.5 / win_length
    return zcrs


def _feature_extractor(wav, sr=_SR):
    mel = librosa.feature.melspectrogram(y=wav, sr=sr, n_fft=int(sr * 0.025), hop_length=int(sr * 0.01), n_mels=128)
    mel = librosa.power_to_db(mel, ref=np.max)
    zcr = _zcr_extractor(wav, win_length=int(sr * 0.025), hop_length=int(sr * 0.01))
    mel = torch.tensor(mel).unsqueeze(0)
    zcr = torch.tensor(zcr).unsqueeze(0)
    zcr = zcr.unsqueeze(1).expand(-1, 128, -1)
    vms = torch.var(mel, dim=1).unsqueeze(1).expand(-1, mel.shape[1], -1)
    feature = torch.stack((mel, vms, zcr), dim=1)
    length = torch.tensor([zcr.shape[-1]])
    return feature, length


class _Conv2dDownsampling(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2), nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2), nn.ReLU())

    def forward(self, x, length):
        pad = 1 - x.shape[-1] % 2
        x = F.pad(x, (0, pad, 0, 0))
        x = self.conv1(x)
        length = (length - 3 + pad) // 2 + 1
        pad = 1 - x.shape[-1] % 2
        x = F.pad(x, (0, pad, 0, 0))
        x = self.conv2(x)
        length = (length - 3 + pad) // 2 + 1
        return x, length


class _Conv1dUpsampling(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.deconv = nn.Sequential(
            nn.ConvTranspose1d(in_channels, out_channels, kernel_size=3, stride=2), nn.ReLU(),
            nn.ConvTranspose1d(out_channels, out_channels, kernel_size=3, stride=2), nn.ReLU(),
        )

    def forward(self, x):
        return self.deconv(x)


class DetectionNet(nn.Module):
    def __init__(self):
        super().__init__()
        from torchaudio.models import Conformer
        self.downsampling = _Conv2dDownsampling(3, 1)
        self.upsampling = _Conv1dUpsampling(128, 128)
        self.linear = nn.Linear(31, 128)
        self.dropout = nn.Dropout(0.1)
        self.conformer = Conformer(input_dim=128, num_heads=4, ffn_dim=256, num_layers=8,
                                   depthwise_conv_kernel_size=31, dropout=0.1)
        self.lstm = nn.LSTM(input_size=128, hidden_size=256, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(512, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, length):
        sequence = x.shape[-1]
        x, length = self.downsampling(x, length)
        x = x.squeeze(1).transpose(1, 2).contiguous()
        x = self.dropout(self.linear(x))
        x = self.conformer(x, length)[0]
        x = x.transpose(1, 2).contiguous()
        x = self.upsampling(x)
        x = x.transpose(1, 2).contiguous()
        x = self.lstm(x)[0]
        x = self.sigmoid(self.fc(x).squeeze(-1))
        return x[:, :sequence]


# --------------------------------------------------------------------------
# Gewichte + Inferenz
# --------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _ensure_weights() -> Path:
    if MODEL_PATH.exists() and _sha256(MODEL_PATH) == MODEL_SHA256:
        return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in MODEL_URLS:
        tmp = MODEL_PATH.with_suffix(".part")
        try:
            print(f"[breath] lade Respiro-en-Gewichte (35 MB) von {url} ...", flush=True)
            urllib.request.urlretrieve(url, tmp)
            if _sha256(tmp) != MODEL_SHA256:
                raise RuntimeError("Prüfsumme stimmt nicht")
            tmp.replace(MODEL_PATH)
            return MODEL_PATH
        except Exception as e:  # nächste Quelle versuchen
            last_err = e
            tmp.unlink(missing_ok=True)
    raise RuntimeError(
        f"Respiro-en-Gewichte konnten nicht geladen werden ({last_err}). Bitte manuell nach "
        f"{MODEL_PATH} legen (https://github.com/ydqmkkx/respiro-en, Datei respiro-en.pt)."
    )


def _get_model():
    global _model
    if _model is None:
        path = _ensure_weights()
        m = DetectionNet()
        try:
            ck = torch.load(str(path), map_location="cpu", weights_only=True)
        except Exception:
            ck = torch.load(str(path), map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model"])
        m.eval()
        _model = m
    return _model


def breath_probabilities(audio: np.ndarray, sr: int) -> np.ndarray:
    """Atem-Wahrscheinlichkeit je 10-ms-Frame (Länge ~ Dauer/10 ms)."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    wav = librosa.resample(audio, orig_sr=sr, target_sr=_SR) if sr != _SR else audio
    model = _get_model()
    chunk, ov = _CHUNK_S * _SR, _OVERLAP_S * _SR
    probs = np.zeros(len(wav) // _HOP + 8, dtype=np.float32)
    pos = 0
    with torch.no_grad():
        while pos < len(wav):
            lo = max(0, pos - ov)
            seg = wav[lo:pos + chunk + ov]
            if len(seg) < _SR // 4:
                break
            f, l = _feature_extractor(seg, _SR)
            out = model(f, l)[0].numpy()
            a = (pos - lo) // _HOP
            core = out[a:a + chunk // _HOP]
            s0 = lo // _HOP + a
            probs[s0:s0 + len(core)] = core[:max(0, len(probs) - s0)]
            pos += chunk
    return probs


def detect_breaths(audio: np.ndarray, sr: int, threshold: float = None, min_s: float = None,
                   merge_gap_s: float = 0.05):
    """Liste (start_s, ende_s) der erkannten Atemzüge. threshold >= 1 = aus."""
    if threshold is None:
        threshold = settings.get("BREATH_DETECT_THRESHOLD")
    if min_s is None:
        min_s = settings.get("BREATH_MIN_S")
    if threshold >= 1.0 or len(audio) == 0:
        return []
    probs = breath_probabilities(audio, sr)
    on = probs > threshold
    runs = []
    i, n = 0, len(on)
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]:
                j += 1
            runs.append([i, j])
            i = j
        else:
            i += 1
    merged = []
    gap = int(round(merge_gap_s / (_HOP / _SR)))
    for r in runs:
        if merged and r[0] - merged[-1][1] <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    min_n = int(round(min_s / (_HOP / _SR)))
    dur = len(audio) / sr
    return [(a * 0.01, min(b * 0.01, dur)) for a, b in merged if b - a >= min_n]


def detect_safe(audio: np.ndarray, sr: int, label: str = ""):
    """Wie detect_breaths, aber ein Fehler (z.B. Gewichte nicht ladbar) bricht
    den Arbeitsschritt nicht ab: Rückgabe [] + Hinweis im Log."""
    try:
        return detect_breaths(audio, sr)
    except Exception as e:
        print(f"[breath] Atemerkennung nicht möglich ({e}) — weiter ohne.", flush=True)
        return []
