"""
Atemzüge leise ziehen oder durch Raumton ersetzen (Tab 2, BREATH_REDUCE_DB > 0;
seit 0.26.0 auch beim Zuschnitt in Tab 3, siehe segment_and_transcribe).

0.25.0 senkte alle PAUSEN pegelabhängig ab — ohne Wirkung, weil rund 2/3 der
Atemzüge lauter als die Pausenschwelle waren. Seit 0.26.0 werden die Atemzüge
selbst gefunden (modules/breath_detect.py, Respiro-en) und gezielt bearbeitet:
 * Modus Absenken: Pegel im Atemabschnitt um `atten_db` senken (wie "De-
   Breather Reduce"), mit Cosinus-Rampen INNERHALB des erkannten Abschnitts,
   damit ein leicht zu weit gefasster Rand nie Sprache beschneidet.
 * Modus Raumton: stattdessen echten Raumton aus den leisesten atemfreien
   Pausen derselben Aufnahme einsetzen (Überblendung an den Rändern); gibt es
   keinen brauchbaren Raumton, Rückfall auf Absenken.
Zeitachse und Sprache bleiben unverändert.
"""
import numpy as np

from modules import pause_detect

_RAMP_S = 0.03


def _ramp_shape(n: int, ramp: int) -> np.ndarray:
    shape = np.ones(n, dtype=np.float32)
    r = min(ramp, n // 2)
    if r > 0:
        up = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, r))).astype(np.float32)
        shape[:r] = up
        shape[-r:] = up[::-1]
    return shape


def _room_tone_bank(mono: np.ndarray, sr: int, breaths, need_s: float):
    """Raumton-Vorrat: leiseste Pausen (>= 0.25 s), die keinen Atem berühren."""
    env_db, hop_s = pause_detect.envelope_db(mono, sr)
    thr = pause_detect.speech_threshold_db(env_db)
    pauses = pause_detect.detect_pauses(env_db, hop_s, thr, 0.25)
    segs = []
    for a, b in pauses:
        if any(not (b + 0.05 <= ba or a - 0.05 >= bb) for ba, bb in breaths):
            continue
        a2, b2 = a + 0.05, b - 0.05
        if b2 - a2 < 0.15:
            continue
        seg = mono[int(a2 * sr):int(b2 * sr)]
        segs.append((float(np.sqrt(np.mean(seg ** 2)) + 1e-9), seg))
    if not segs:
        return None
    segs.sort(key=lambda t: t[0])
    keep = segs[:max(1, int(np.ceil(len(segs) * 0.3)))]
    bank = np.concatenate([s for _, s in keep]).astype(np.float32)
    return bank if len(bank) / sr >= max(0.2, min(need_s, 0.5)) else None


def reduce_breaths(audio: np.ndarray, sr: int, atten_db: float, breaths, room_tone: bool = False):
    """Gibt (neues_audio, anzahl, summe_s, modus) zurück; `breaths` =
    Liste (start_s, ende_s) aus breath_detect.detect_breaths."""
    audio = np.asarray(audio, dtype=np.float32)
    if atten_db <= 0 or len(audio) == 0 or not breaths:
        return audio, 0, 0.0, "aus"
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    ramp = int(_RAMP_S * sr)
    g = 10.0 ** (-atten_db / 20.0)
    bank = _room_tone_bank(mono, sr, breaths, max(b - a for a, b in breaths)) if room_tone else None
    mode = "Raumton" if bank is not None else "abgesenkt"
    rng = np.random.default_rng(0)

    gain = np.ones(len(mono), dtype=np.float32)
    out = audio.copy()
    n_done, total_s = 0, 0.0
    for a, b in breaths:
        i0, i1 = max(0, int(a * sr)), min(len(mono), int(b * sr))
        n = i1 - i0
        if n < 8:
            continue
        w = _ramp_shape(n, ramp)
        if bank is not None:
            if len(bank) >= n:
                p = int(rng.integers(0, len(bank) - n + 1))
                tone = bank[p:p + n]
            else:
                tone = np.resize(bank, n)
            seg = out[i0:i1]
            if seg.ndim > 1:
                tone = tone[:, None]
                ww = w[:, None]
            else:
                ww = w
            out[i0:i1] = seg * (1.0 - ww) + tone * ww
        else:
            gain[i0:i1] = np.minimum(gain[i0:i1], 1.0 - (1.0 - g) * w)
        n_done += 1
        total_s += n / sr
    if bank is None:
        out = out * (gain[:, None] if out.ndim > 1 else gain)
    return out.astype(np.float32), n_done, total_s, mode
