"""
Musik-Markierung je Clip (seit 0.31.3; ersetzt die Intervall-Erkennung aus 0.31.2).

Idee (Pete): Die Trenn-Engine (UVR/Demucs) liefert zwei Spuren. Wo die Nicht-Sprach-Spur
laut ist, war im Original Musik. Dieses Wissen geht nach dem Herausrechnen verloren —
deshalb wird es in Tab 2 je Datei gemessen und gespeichert (data/current/music/<Datei>.json:
Pegel beider Spuren je 0,5-s-Fenster, Rohwerte, keine Entscheidung). Erst später, mit den
aktuellen Einstellungen, wird je Clip gerechnet, welcher Anteil seiner Fenster Musik hatte:

 * Tab 4 zeigt die Spalte "♪" (z.B. "♪ 40%") und hat den Filter "Nur Clips mit Musik".
 * Modus "Musik herausschneiden": das ORIGINAL (ungetrennt) wird verwendet, und Clips mit
   Musik werden in Tab 3 gleich nach dem Schneiden verworfen. Das Audio wird nie
   zerschnitten, die Zeitachse bleibt unverändert, es gibt keine Bruchstücke.
 * Modus "Musik herausrechnen": nichts wird verworfen, nur markiert.

Fenster gilt als Musik, wenn die Nicht-Sprach-Spur
   (a) höchstens MUSIC_MARK_ABS_DB unter dem Sprechpegel (90. Perzentil der Sprachspur) liegt
       (sonst nur Raumrauschen) und
   (b) mindestens MUSIC_MARK_FLOOR_DB über ihrem eigenen Ruhe-Boden in dieser Datei
       (10. Perzentil) liegt.
(Die Bedingung "höchstens X dB leiser als die Sprache" aus 0.31.2 entfällt: Musik unter
Sprache ist meist 15-30 dB leiser als die Sprache und wurde deshalb nicht gefunden.)
Ein Clip gilt als "mit Musik", wenn mindestens MUSIC_MARK_MIN_FRAC seiner Fenster Musik haben.
"""
import json
from pathlib import Path

import numpy as np

import config
from modules import settings

WIN_S = 0.5
_CACHE = {}


def _music_dir() -> Path:
    return Path(config.CURRENT_RUN_DIR) / "music"


def _win_db(x: np.ndarray, n_win: int, win: int) -> np.ndarray:
    out = np.full(n_win, -120.0)
    for i in range(n_win):
        seg = x[i * win:(i + 1) * win]
        if len(seg):
            out[i] = 20.0 * np.log10(np.sqrt(np.mean(np.square(seg))) + 1e-9)
    return out


def has_stems(other: np.ndarray) -> bool:
    """False, wenn keine echte Trennung lief (Durchreichen liefert eine leere Nicht-Sprach-Spur)."""
    other = np.asarray(other)
    return other.size > 0 and float(np.max(np.abs(other))) > 1e-6


def measure_stems(vocals: np.ndarray, other: np.ndarray, sr: int) -> dict:
    """Rohmessung: Pegel (dB) je 0,5-s-Fenster für Sprach- und Nicht-Sprach-Spur."""
    v = np.asarray(vocals, dtype=np.float32)
    o = np.asarray(other, dtype=np.float32)
    if v.ndim > 1:
        v = v.mean(axis=1)
    if o.ndim > 1:
        o = o.mean(axis=1)
    n = min(len(v), len(o))
    win = max(1, int(WIN_S * sr))
    n_win = int(np.ceil(n / win)) if n else 0
    return {"win_s": WIN_S, "dur": n / float(sr) if sr else 0.0,
            "vocals_db": [round(float(x), 1) for x in _win_db(v[:n], n_win, win)],
            "other_db": [round(float(x), 1) for x in _win_db(o[:n], n_win, win)]}


def flag_windows(meas: dict) -> np.ndarray:
    vdb = np.asarray(meas.get("vocals_db", []), dtype=float)
    odb = np.asarray(meas.get("other_db", []), dtype=float)
    if len(vdb) < 2 or len(odb) != len(vdb):
        return np.zeros(len(odb), dtype=bool)
    level = float(np.percentile(vdb, 90))
    floor_o = float(np.percentile(odb, 10))
    return (odb >= level - settings.get("MUSIC_MARK_ABS_DB")) & (odb >= floor_o + settings.get("MUSIC_MARK_FLOOR_DB"))


def describe(name: str, meas: dict, mode: str) -> str:
    vdb = np.asarray(meas.get("vocals_db", []), dtype=float)
    odb = np.asarray(meas.get("other_db", []), dtype=float)
    if len(vdb) < 2:
        line = f"[music] {name}: zu kurz für die Messung"
    else:
        fl = flag_windows(meas)
        line = (f"[music] {name}: Sprechpegel {np.percentile(vdb, 90):.0f} dB, Nicht-Sprach-Spur Ruhe-Boden "
                f"{np.percentile(odb, 10):.0f} dB / Median {np.median(odb):.0f} dB / Maximum {odb.max():.0f} dB; "
                f"{int(fl.sum())}/{len(fl)} Fenster ({fl.sum() * meas['win_s']:.0f} s) mit Musik gemessen "
                f"(Modus: {'herausschneiden' if mode == 'cut' else 'herausrechnen'})")
    print(line, flush=True)
    return line


def save_measure(stem: str, meas: dict, mode: str) -> None:
    d = _music_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{stem}.json").write_text(json.dumps({**meas, "mode": mode}), encoding="utf-8")
    _CACHE.clear()


def clear_measure(stem: str) -> None:
    p = _music_dir() / f"{stem}.json"
    if p.exists():
        p.unlink()
    _CACHE.clear()


def load_measure(source_file) -> dict:
    """Messung zur verarbeiteten Datei (Name mit oder ohne .wav) oder None."""
    p = _music_dir() / f"{Path(str(source_file)).stem}.json"
    try:
        if not p.exists():
            return None
        key = (str(p), p.stat().st_mtime_ns)
        hit = _CACHE.get(key)
        if hit is None:
            hit = json.loads(p.read_text(encoding="utf-8"))
            hit["_flags"] = flag_windows(hit)
            _CACHE.clear()
            _CACHE[key] = hit
        return hit
    except Exception as e:
        print(f"[music] {p.name}: nicht lesbar ({type(e).__name__}: {e}) — ignoriert", flush=True)
        return None


def clip_fraction(source_file, start_s: float, end_s: float):
    """Anteil der Fenster eines Clips, die Musik hatten (0..1); None = keine Messung vorhanden.
    Flags werden aus den gespeicherten Rohwerten mit den AKTUELLEN Einstellungen berechnet."""
    meas = load_measure(source_file)
    if not meas:
        return None
    meas["_flags"] = flag_windows(meas)  # Einstellungen können sich geändert haben
    flags = meas["_flags"]
    w = meas["win_s"]
    if len(flags) == 0 or end_s <= start_s:
        return 0.0
    a = max(0, int(start_s / w))
    b = min(len(flags), int(np.ceil(end_s / w)))
    if b <= a:
        return 0.0
    return float(flags[a:b].mean())


def is_music(frac) -> bool:
    return frac is not None and frac >= settings.get("MUSIC_MARK_MIN_FRAC") and frac > 0


def clip_label(entry) -> str:
    """Text für die Tab-4-Spalte "♪": leer oder z.B. "♪ 40%"."""
    frac = clip_fraction(entry.source_file, entry.start_s, entry.end_s)
    return f"♪ {frac * 100:.0f}%" if is_music(frac) else ""


def file_mode(source_file) -> str:
    meas = load_measure(source_file)
    return (meas or {}).get("mode", "")
