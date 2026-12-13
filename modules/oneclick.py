"""
One-Click-Dataset (seit 0.32.0) — Hilfsfunktionen. Der Ablauf selbst steht in app.py
(handle_oneclick), damit er dieselben Handler wie die Einzel-Tabs benutzt.

 * set_reference(): ein kurzer Clip NUR mit der Zielstimme -> Stimm-Fingerabdruck
   (speaker_select target.npy). Ersetzt die manuelle Sprecher-Auswahl (Tab 2b).
 * classify(): sortiert einen Clip nach "hochwertig" oder "zu prüfen" (mit Gründen).
 * stash/restore: Beim Start in einem bereits benutzten Lauf wird ein frischer Lauf angelegt;
   die Roh-Dateien (und der Fingerabdruck) werden dabei in den neuen Lauf übernommen.
 * StageProgress: bildet den Fortschritt der Teilschritte auf einen Gesamtbalken ab.
"""
import shutil
import tempfile
from pathlib import Path

import numpy as np

import config
from modules import settings, speaker_select, music_detect

# "Standard-Variante" von Tab 2 — fest, unabhängig von den Haken in der Oberfläche.
DEFAULT_STEPS = ["separate", "denoise", "pausefill", "breath"]
DEFAULT_ENGINE = "uvr"
DEFAULT_MUSIC_MODE = "remove_music"

REFERENCE_MIN_S = 3.0          # kürzer lässt sich keine Stimme zuverlässig fingerabdrucken
REFERENCE_WARN_COHESION = 0.55  # 5%-Wert der Fenster-Ähnlichkeit zum Mittel: darunter vermutlich mehrere Stimmen/Musik


class StageProgress:
    """Callable wie gr.Progress, bildet [0..1] auf das Teilstück [lo, hi] des Gesamtbalkens ab."""

    def __init__(self, progress, lo: float, hi: float, label: str):
        self.progress, self.lo, self.hi, self.label = progress, lo, hi, label

    def __call__(self, frac=0, desc=None, **_kw):
        try:
            f = float(frac or 0)
        except (TypeError, ValueError):
            f = 0.0
        f = self.lo + (self.hi - self.lo) * max(0.0, min(1.0, f))
        d = self.label if not desc or desc == "..." else f"{self.label} — {desc}"
        self.progress(f, desc=d)


# ---------------------------------------------------------------------
# Referenz-Stimme
# ---------------------------------------------------------------------
def set_reference(path) -> dict:
    """Berechnet den Stimm-Fingerabdruck aus einem Clip, der nur die Zielstimme enthält, und
    speichert ihn als Zielstimme (SPEAKERS_DIR/target.npy). Wirft ValueError bei zu kurzem Audio.
    Gibt {"duration_s", "windows", "cohesion", "warning"} zurück."""
    from modules.audio_io import _load_audio_any
    import librosa
    audio, sr = _load_audio_any(Path(path))
    audio = np.asarray(audio, dtype=np.float32)
    if sr != speaker_select.SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=speaker_select.SR)
    dur = len(audio) / speaker_select.SR
    if dur < REFERENCE_MIN_S:
        raise ValueError(f"Referenz-Clip zu kurz ({dur:.1f} s) — bitte mindestens {REFERENCE_MIN_S:.0f} s, besser 10–60 s reine Zielstimme.")
    win_s = float(settings.get("SPEAKER_WINDOW_S"))
    hop_s = float(settings.get("SPEAKER_HOP_S"))
    starts, frac, _env, _hop, _thr = speaker_select.make_windows(audio, win_s, hop_s)
    keep = np.where(frac >= speaker_select.MIN_SPEECH_FRACTION)[0]
    if len(keep) < 2:
        keep = np.arange(len(starts))
    wlen = int(win_s * speaker_select.SR)
    waves = np.zeros((len(keep), wlen), np.float32)
    for j, idx in enumerate(keep):
        i0 = int(starts[idx] * speaker_select.SR)
        chunk = audio[i0:i0 + wlen]
        waves[j, :len(chunk)] = chunk
    try:
        emb = speaker_select.embed_batch(waves)
    finally:
        speaker_select.release_model()
    vec = speaker_select._l2(emb.mean(axis=0, keepdims=True))[0]
    sims = emb @ vec
    cohesion = float(np.percentile(sims, 5)) if len(sims) else 0.0
    speaker_select.SPEAKERS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(speaker_select.SPEAKERS_DIR / "target.npy", vec)
    warning = ""
    if cohesion < REFERENCE_WARN_COHESION:
        warning = (f"Die Fenster des Referenz-Clips ähneln einander nur wenig (5%-Wert {cohesion:.2f}) — "
                   "enthält er mehrere Stimmen oder Musik? Besser ein Stück mit ausschließlich der Zielstimme nehmen.")
    return {"duration_s": dur, "windows": int(len(keep)), "cohesion": cohesion, "warning": warning}


# ---------------------------------------------------------------------
# Einteilung hochwertig / zu prüfen
# ---------------------------------------------------------------------
def classify(entry, good_min: float = None, music_to_review: bool = None) -> tuple:
    """Gibt ("hochwertig" | "zu_pruefen", [Gründe]) zurück."""
    if good_min is None:
        good_min = float(settings.get("ONECLICK_GOOD_MIN_SCORE"))
    if music_to_review is None:
        music_to_review = int(settings.get("ONECLICK_MUSIC_TO_REVIEW")) == 1
    reasons = []
    if not (entry.text or "").strip():
        reasons.append("kein Text")
    if entry.asr_confidence is None:
        reasons.append("Round-Trip nicht bewertet")
    elif entry.asr_confidence < good_min:
        reasons.append(f"Round-Trip {entry.asr_confidence:.2f} < {good_min:.2f}")
    if music_to_review:
        try:
            frac = music_detect.clip_fraction(entry.source_file, entry.start_s, entry.end_s)
        except Exception:
            frac = None
        if music_detect.is_music(frac):
            reasons.append(f"♪ Musik im Original ({frac * 100:.0f} %)")
    return ("zu_pruefen" if reasons else "hochwertig"), reasons


# ---------------------------------------------------------------------
# Neuer Lauf mit Übernahme der Eingaben
# ---------------------------------------------------------------------
def run_has_pipeline_data() -> bool:
    """True, wenn im aktiven Lauf schon Ergebnisse aus Tab 2–4 liegen (nicht nur Roh-Dateien)."""
    if any(Path(config.PROCESSED_DIR).glob("*.wav")):
        return True
    if any(Path(config.SEGMENTS_DIR).glob("*")):
        return True
    return False


def stash_inputs() -> dict:
    """Sichert Roh-Dateien und Zielstimmen-Fingerabdruck in einen Temp-Ordner (vor dem Anlegen eines neuen Laufs)."""
    tmp = Path(tempfile.mkdtemp(prefix="pdg_oneclick_"))
    raw = []
    for f in sorted(Path(config.RAW_DIR).glob("*.wav")):
        shutil.copy2(f, tmp / f.name)
        raw.append(f.name)
    target = None
    t = speaker_select.SPEAKERS_DIR / "target.npy"
    if t.exists():
        shutil.copy2(t, tmp / "target.npy")
        target = "target.npy"
    return {"tmp": str(tmp), "raw": raw, "target": target}


def restore_inputs(stash: dict) -> None:
    tmp = Path(stash["tmp"])
    Path(config.RAW_DIR).mkdir(parents=True, exist_ok=True)
    for name in stash["raw"]:
        shutil.copy2(tmp / name, Path(config.RAW_DIR) / name)
    if stash.get("target"):
        speaker_select.SPEAKERS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tmp / stash["target"], speaker_select.SPEAKERS_DIR / "target.npy")
    shutil.rmtree(tmp, ignore_errors=True)
