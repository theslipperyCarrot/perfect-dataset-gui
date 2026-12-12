"""
Musikreste in Sprechpausen durch sauberen Raumton ersetzen (seit 0.31.0, Tab 2).

Hintergrund: Auch die beste Trennung (UVR) lässt etwas Musik durch. In der
Sprache fällt das kaum auf (sie maskiert es), in den Sprechpausen aber sehr
deutlich. Statt noch mehr zu trennen, wird dort überschrieben:

 * Sprechpegel = 90. Perzentil der Pegelhüllkurve.
 * Pause = Lauf unter (Sprechpegel - PAUSEFILL_REL_DB), mind. PAUSEFILL_MIN_PAUSE_S.
 * Liegt der Pegel der Pause schon unter (Sprechpegel - PAUSEFILL_CLEAN_DB), ist
   sie sauber und bleibt unangetastet. Dazwischen (typisch 20-30 dB unter der
   Sprache) steckt der Musikrest -> wird durch Raumton ersetzt.
 * Raumton = die leisesten Pausen derselben Aufnahme (wie bei der Atem-
   Behandlung). Gibt es keinen mindestens 1 s langen, wirklich ruhigen Vorrat,
   passiert NICHTS (lieber keine Änderung als ein Brummen).
 * Sprache bleibt unberührt: an beiden Pausenrändern bleibt PAUSEFILL_MARGIN_S
   unverändert, der Rest wird mit Cosinus-Rampen überblendet. Zeitachse unverändert.
"""
import numpy as np

from modules import pause_detect, settings
from modules.breath_reduce import _ramp_shape, _room_tone_bank

_RAMP_S = 0.04
_MIN_INTERIOR_S = 0.12
_MIN_BANK_S = 1.0
_MIN_GAIN_DB = 4.0   # nur ersetzen, wenn der Raumton mind. so viel leiser ist


def _db(x: np.ndarray) -> float:
    return float(20.0 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9)) if len(x) else -180.0


def _tone(bank: np.ndarray, n: int, rng, sr: int) -> np.ndarray:
    """n Samples Raumton aus zufälligen Stücken des Vorrats, 20 ms überblendet."""
    if len(bank) >= n:
        p = int(rng.integers(0, len(bank) - n + 1))
        return bank[p:p + n].copy()
    xf = int(0.02 * sr)
    out = np.zeros(0, dtype=np.float32)
    while len(out) < n:
        L = min(len(bank), n - len(out) + xf)
        p = int(rng.integers(0, len(bank) - L + 1))
        piece = bank[p:p + L].copy()
        if len(out) and len(piece) > xf:
            w = np.linspace(0.0, 1.0, xf, dtype=np.float32)
            out[-xf:] = out[-xf:] * (1 - w) + piece[:xf] * w
            piece = piece[xf:]
        out = np.concatenate([out, piece])
    return out[:n]


def fill_pauses(audio: np.ndarray, sr: int, rel_db: float = None, clean_db: float = None,
                min_pause_s: float = None, margin_s: float = None) -> tuple:
    """Gibt (audio, anzahl, summe_s, info_dict) zurück. info_dict: level_db,
    tone_db, reason (falls nichts getan wurde)."""
    if rel_db is None:
        rel_db = settings.get("PAUSEFILL_REL_DB")
    if clean_db is None:
        clean_db = settings.get("PAUSEFILL_CLEAN_DB")
    if min_pause_s is None:
        min_pause_s = settings.get("PAUSEFILL_MIN_PAUSE_S")
    if margin_s is None:
        margin_s = settings.get("PAUSEFILL_MARGIN_S")
    audio = np.asarray(audio, dtype=np.float32)
    info = {"level_db": None, "tone_db": None, "reason": ""}
    if len(audio) == 0:
        info["reason"] = "leer"
        return audio, 0, 0.0, info
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    env_db, hop_s = pause_detect.envelope_db(mono, sr)
    level = float(np.percentile(env_db, 90))
    info["level_db"] = level
    hi_thr = level - rel_db
    lo_db = level - clean_db
    pauses = pause_detect.detect_pauses(env_db, hop_s, hi_thr, min_pause_s)
    if not pauses:
        info["reason"] = "keine Pausen gefunden"
        return audio, 0, 0.0, info

    # Raumton-Vorrat: leiseste Pausen, die selbst sauber genug sind
    bank = _room_tone_bank(mono, sr, [], 1.0)
    if bank is None or len(bank) / sr < _MIN_BANK_S:
        info["reason"] = "kein ausreichend langer ruhiger Raumton-Vorrat (< 1 s)"
        return audio, 0, 0.0, info
    tone_db = _db(bank)
    info["tone_db"] = tone_db
    if tone_db > lo_db + 3.0:
        info["reason"] = (f"Raumton-Vorrat selbst nicht sauber genug ({tone_db:.0f} dB, "
                          f"gefordert unter {lo_db + 3.0:.0f} dB)")
        return audio, 0, 0.0, info

    rng = np.random.default_rng(0)
    out = audio.copy()
    ramp = int(_RAMP_S * sr)
    n_done, total_s = 0, 0.0
    for a, b in pauses:
        i0 = int((a + margin_s) * sr)
        i1 = int((b - margin_s) * sr)
        i0, i1 = max(0, i0), min(len(mono), i1)
        if (i1 - i0) < int(_MIN_INTERIOR_S * sr):
            continue
        seg_db = _db(mono[i0:i1])
        if seg_db <= lo_db or seg_db < tone_db + _MIN_GAIN_DB:
            continue   # schon sauber
        n = i1 - i0
        w = _ramp_shape(n, ramp)
        tone = _tone(bank, n, rng, sr)
        if out.ndim > 1:
            tone = tone[:, None]
            w = w[:, None]
        out[i0:i1] = out[i0:i1] * (1.0 - w) + tone * w
        n_done += 1
        total_s += n / sr
    if n_done == 0:
        info["reason"] = "alle Pausen schon sauber"
    return out.astype(np.float32), n_done, total_s, info
