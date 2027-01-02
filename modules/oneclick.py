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
REFERENCE_GOOD_S = 15.0         # darunter Hinweis: mehr Referenz-Material macht die Erkennung stabiler
REFERENCE_ODD_FILE_SIM = 0.45   # Datei, deren Fenster im Mittel so wenig zum Gesamt-Fingerabdruck passen, wird gemeldet
REFERENCE_WARN_COHESION = 0.40  # 5%-Wert der Fenster-Ähnlichkeit zum Mittel (nur gute Fenster, s. u.): darunter vermutlich mehrere Stimmen/Musik
REFERENCE_QUALITY_SPEECH = 0.85 # 0.35.3: Für die Einheitlichkeit zählen nur Fenster, die fast nur Sprache enthalten ...
REFERENCE_QUALITY_DB = 12.0     # ... und höchstens so viele dB leiser als das mittlere Fenster sind (Pausen, Atem, Ausklingen fallen heraus)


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
def _ref_windows(path) -> tuple:
    """Fenster-Einbettungen EINER Referenz-Datei -> (emb, Dauer in s, gut). "gut" (bool je Fenster): fast nur Sprache und
    nicht deutlich leiser als der Durchschnitt — nur für die Einheitlichkeits-Messung, nicht für den Fingerabdruck."""
    from modules.audio_io import _load_audio_any
    import librosa
    audio, sr = _load_audio_any(Path(path))
    audio = np.asarray(audio, dtype=np.float32)
    if sr != speaker_select.SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=speaker_select.SR)
    dur = len(audio) / speaker_select.SR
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
    lev = np.array([20.0 * np.log10(np.sqrt(np.mean(w ** 2)) + 1e-9) for w in waves])
    good = (frac[keep] >= REFERENCE_QUALITY_SPEECH) & (lev >= np.median(lev) - REFERENCE_QUALITY_DB)
    return speaker_select.embed_batch(waves), dur, good


def set_reference(paths) -> dict:
    """Berechnet den Stimm-Fingerabdruck aus EINEM ODER MEHREREN Clips, die nur die Zielstimme enthalten
    (seit 0.33.0 mehrere: z. B. viele kurze Clips aus einem früheren Lauf), und speichert ihn als Zielstimme
    (SPEAKERS_DIR/target.npy). Alle Fenster aller Dateien zählen gleich. Wirft ValueError bei zu wenig Audio.
    Gibt {"duration_s", "windows", "files", "cohesion", "odd_files", "warning"} zurück."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    paths = [p for p in paths if p]
    embs, durs, used, goods = [], [], [], []
    try:
        for p in paths:
            try:
                e, d, g = _ref_windows(p)
            except Exception as ex:
                print(f"[oneclick] Referenz {Path(p).name}: übersprungen ({type(ex).__name__}: {ex})", flush=True)
                continue
            if d < 0.8 or len(e) == 0:
                continue
            embs.append(e)
            goods.append(g)
            durs.append(d)
            used.append(Path(p).name)
    finally:
        speaker_select.release_model()
    dur = float(sum(durs))
    if dur < REFERENCE_MIN_S:
        raise ValueError(f"Referenz zu kurz ({dur:.1f} s) — bitte mindestens {REFERENCE_MIN_S:.0f} s, besser 15–60 s reine Zielstimme.")
    emb = np.concatenate(embs, axis=0)
    vec = speaker_select._l2(emb.mean(axis=0, keepdims=True))[0]
    # Ausreißer-Dateien: Mittelwert der Fenster-Ähnlichkeit einer Datei zum Gesamt-Fingerabdruck
    per_file = [float((e @ vec).mean()) for e in embs]
    odd = [f"{n} ({m:.2f})" for n, m in zip(used, per_file) if m < REFERENCE_ODD_FILE_SIM and len(used) > 2]
    sims = emb @ vec
    good = np.concatenate(goods) if goods else np.zeros(len(sims), dtype=bool)
    if good.sum() >= 20:          # genug gute Fenster: nur diese bewerten (Pausen/Atem ziehen den 5%-Wert sonst künstlich herunter)
        sims = sims[good]
    cohesion = float(np.percentile(sims, 5)) if len(sims) else 0.0
    speaker_select.SPEAKERS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(speaker_select.SPEAKERS_DIR / "target.npy", vec)
    warning = ""
    if cohesion < REFERENCE_WARN_COHESION:
        warning = (f"Einzelne Fenster der Referenz weichen deutlich vom Durchschnitt ab (5%-Wert {cohesion:.2f}, Richtwert ab "
                   f"{REFERENCE_WARN_COHESION:.2f}). Bei nur einer Stimme ist das meist unkritisch; bei mehreren Stimmen oder Musik wäre der Wert "
                   "deutlich niedriger. Ob die Referenz taugt, zeigt Schritt 4 („… Dateien mit passender Stimme“).")
    if odd:
        warning += (" " if warning else "") + "Auffällig abweichende Datei(en): " + ", ".join(odd) + " — vermutlich andere Stimme, bitte prüfen."
    if dur < REFERENCE_GOOD_S:
        warning += (" " if warning else "") + f"Nur {dur:.0f} s Referenz — mit 15–60 s wird die Erkennung stabiler."
    return {"duration_s": dur, "windows": int(len(emb)), "files": len(used), "cohesion": cohesion,
            "odd_files": odd, "warning": warning}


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
    try:
        from modules import clip_speaker
        rec = clip_speaker.flag_for(entry)
        if clip_speaker.is_foreign(rec):
            reasons.append(clip_speaker.describe(rec))
    except Exception:
        pass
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
