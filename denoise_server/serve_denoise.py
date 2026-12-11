"""
Eigenständiger DeepFilterNet-Denoise-Server für die Perfect Dataset GUI.

Läuft bewusst getrennt vom Hauptprozess: DeepFilterNet (aktuell max. 0.5.6)
braucht zwingend numpy<2.0, was mit modernen whisperx/ctranslate2-Versionen
(numpy>=2.0) im Hauptprojekt nicht in derselben Umgebung koexistieren kann.

Start: uvicorn serve_denoise:app --port 8051
(siehe START.sh im Projekt-Wurzelverzeichnis für den kombinierten Start)
"""
import gc
import sys
import types
import importlib.abc
import importlib.machinery
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse

app = FastAPI(title="Denoise-Server (Perfect Dataset GUI)")

_model = None
_df_state = None
_patched = False


class _DummyAny:
    def __call__(self, *a, **k):
        return _DummyAny()

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _DummyAny()


class _PermissiveModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _DummyAny()


class _TorchaudioBackendShimLoader(importlib.abc.Loader):
    def create_module(self, spec):
        mod = _PermissiveModule(spec.name)
        mod.__path__ = []
        return mod

    def exec_module(self, module):
        pass


class _TorchaudioBackendShimFinder(importlib.abc.MetaPathFinder):
    PREFIX = "torchaudio.backend"

    def find_spec(self, fullname, path, target=None):
        if fullname == self.PREFIX or fullname.startswith(self.PREFIX + "."):
            return importlib.machinery.ModuleSpec(
                fullname, _TorchaudioBackendShimLoader(), is_package=True,
            )
        return None


def _ensure_torchaudio_compat():
    """Eigenständige Variante des Kompat-Shims aus dem Hauptprojekt
    (modules/torchaudio_compat.py) — läuft hier in einer eigenen venv.
    WICHTIG: braucht auch den Meta-Path-Finder für 'torchaudio.backend.*'
    (nicht nur einzelne Attribute), da df/io.py explizit
    'from torchaudio.backend.common import AudioMetaData' importiert."""
    global _patched
    if _patched:
        return
    import torch
    import torchaudio

    if not getattr(torch.load, "_pdg_patched", False):
        _original_load = torch.load

        def _patched_load(*args, **kwargs):
            kwargs["weights_only"] = False
            return _original_load(*args, **kwargs)

        _patched_load._pdg_patched = True
        torch.load = _patched_load

    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]
    if not hasattr(torchaudio, "get_audio_backend"):
        torchaudio.get_audio_backend = lambda: "soundfile"
    if not hasattr(torchaudio, "set_audio_backend"):
        torchaudio.set_audio_backend = lambda name=None: None
    if not hasattr(torchaudio, "AudioMetaData"):
        class _AudioMetaDataShim:
            pass
        torchaudio.AudioMetaData = _AudioMetaDataShim

    try:
        import torchaudio.backend  # noqa: F401
    except ModuleNotFoundError:
        if not any(isinstance(f, _TorchaudioBackendShimFinder) for f in sys.meta_path):
            sys.meta_path.insert(0, _TorchaudioBackendShimFinder())

    _patched = True


def _load_model():
    """Lazy-Load, damit der Server sofort hochfährt und das Modell erst
    beim ersten Request lädt (und damit auch erst dann Gewichte holt)."""
    global _model, _df_state
    if _model is None:
        _ensure_torchaudio_compat()
        from df.enhance import init_df
        _model, _df_state, _ = init_df()
    return _model, _df_state


def _release_model():
    """Modell nach JEDER Anfrage wieder aus dem GPU-Speicher entfernen,
    statt es dauerhaft resident zu halten (gleiches Prinzip wie bei
    separator_server ab 0.20.4). DeepFilterNet3 ist klein und lädt sehr
    schnell (deutlich unter 1s) — die Kosten für erneutes Laden pro Datei
    sind vernachlässigbar, der freigewordene VRAM zählt hier mehr."""
    global _model, _df_state
    _model = None
    _df_state = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


@app.get("/health")
def health():
    return {"status": "ok"}


CHUNK_S = 45.0    # längere Dateien werden in Abschnitten verarbeitet (0.28.3)
CONTEXT_S = 1.5   # Einschwing-Kontext links/rechts je Abschnitt (wird verworfen)


def _vram_mib():
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.memory_reserved() / 1024 / 1024)
    except Exception:
        pass
    return 0


@app.post("/free")
def free():
    """GPU-Speicher dieses Prozesses freigeben (vom Client aufgerufen, wenn
    ein anderer Server keinen VRAM mehr bekommt)."""
    before = _vram_mib()
    _release_model()
    return {"reserved_mib_before": before, "reserved_mib_after": _vram_mib()}


def _enhance_chunked(model, df_state, audio, sr, enhance, torch):
    """Ganze Datei in einem Rutsch (bisher) braucht bei langen Aufnahmen
    mehrere GB VRAM; deshalb Abschnitte von CHUNK_S mit CONTEXT_S Einschwing-
    Kontext. Kurze Dateien laufen weiter in einem Stück."""
    n = audio.shape[-1]
    chunk, ctx = int(CHUNK_S * sr), int(CONTEXT_S * sr)
    if n <= chunk + 2 * ctx:
        out = enhance(model, df_state, torch.from_numpy(np.ascontiguousarray(audio)))
        return out.detach().cpu().numpy()
    parts = []
    for s0 in range(0, n, chunk):
        e0 = min(n, s0 + chunk)
        a0, b0 = max(0, s0 - ctx), min(n, e0 + ctx)
        seg = torch.from_numpy(np.ascontiguousarray(audio[..., a0:b0]))
        out = enhance(model, df_state, seg).detach().cpu().numpy()
        parts.append(out[..., s0 - a0: s0 - a0 + (e0 - s0)])
        del seg, out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return np.concatenate(parts, axis=-1)


@app.post("/denoise")
async def denoise(file: UploadFile = File(...)):
    error = None
    out_path = None
    try:
        import torch
        _ensure_torchaudio_compat()  # MUSS vor 'from df.enhance import enhance' passieren
        from df.enhance import enhance

        model, df_state = _load_model()
        target_sr = df_state.sr()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_in:
            tmp_in.write(await file.read())
            tmp_in.flush()

            audio, sr = sf.read(tmp_in.name, always_2d=True, dtype="float32")
            audio = audio.T  # (Samples, Kanäle) -> (Kanäle, Samples)
            if sr != target_sr:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr, axis=-1)
            if audio.shape[0] > 1:
                audio = audio.mean(axis=0, keepdims=True)

            enhanced_np = _enhance_chunked(model, df_state, audio, target_sr, enhance, torch)
            if enhanced_np.ndim == 2:
                enhanced_np = enhanced_np[0]

        out_path = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        sf.write(out_path, enhanced_np, target_sr, subtype="PCM_16")
    except Exception as e:  # Text merken, Exception selbst NICHT weiterreichen (s.u.)
        error = f"{type(e).__name__}: {e}"
        import traceback
        traceback.print_exc()
    finally:
        # 0.28.3: Bei einem Fehler hielt das Traceback-Objekt die GPU-Tensoren
        # (z.B. bei Out-of-Memory) weiter fest -> der Server blieb dauerhaft bei
        # ~8 GB VRAM, und UVR bekam danach nichts mehr ("500" bei jeder Datei).
        # Darum wird die Exception hier abgefangen, in Text verwandelt und der
        # Speicher erst DANACH freigegeben.
        _release_model()
    if error is not None:
        raise HTTPException(status_code=500, detail=error)
    return FileResponse(out_path, media_type="audio/wav")
