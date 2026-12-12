"""
Modus "Musik herausschneiden" (Tab 2, seit 0.31.2).

Zwei klar getrennte Wege im Tab 2:
 * "Musik herausrechnen": die Trenn-Engine rechnet die Musik heraus, die Sprach-
   spur bleibt erhalten (bisheriges Verhalten).
 * "Musik herausschneiden": Die Engine läuft NUR als Messgerät. Ausgegeben wird das
   ORIGINAL (ungetrennt, also ohne Trenn-Artefakte); Stellen mit Musik werden als
   "verworfen" markiert und in Tab 3 sowie im Export wie fremde Sprecher
   ausgelassen (Sprache UND Musik dort entfallen). Das Audio wird nicht zerschnitten,
   die Zeitachse bleibt unverändert.

Erkennung (aus den beiden Stems der Engine, Fenster MUSIC_CUT_WINDOW_S):
   Ein Fenster gilt als Musik, wenn die Nicht-Sprach-Spur
     (a) mindestens MUSIC_CUT_ABS_DB unter dem Sprechpegel (90. Perzentil der Sprach-
         spur) liegt oder lauter  -> nicht nur Raumrauschen, und
     (b) höchstens MUSIC_CUT_REL_DB leiser ist als die Sprachspur im selben Fenster
         -> Musik ist hörbar neben/über der Sprache, und
     (c) mindestens MUSIC_CUT_FLOOR_DB über dem eigenen Ruhe-Boden der Nicht-Sprach-
         spur dieser Datei (10. Perzentil) -> gleichmäßiges Raumrauschen zählt nie,
         auch nicht in langen Sprechpausen.
   Einzelne Fenster werden verbunden/ignoriert (MUSIC_CUT_MIN_S), Ränder um
   MUSIC_CUT_PAD_S erweitert. Betrifft das mehr als MAX_FRACTION einer Datei, wird die
   Erkennung als Fehlalarm verworfen (Warnung im Log, nichts wird ausgelassen).
Die Ergebnisse stehen je Datei als JSON in data/current/music/.
"""
import json
from pathlib import Path

import numpy as np

import config
from modules import settings

MAX_FRACTION = 0.6


def _music_dir() -> Path:
    return Path(config.CURRENT_RUN_DIR) / "music"


def _win_db(x: np.ndarray, n_win: int, win: int) -> np.ndarray:
    out = np.full(n_win, -120.0)
    for i in range(n_win):
        seg = x[i * win:(i + 1) * win]
        if len(seg):
            out[i] = 20.0 * np.log10(np.sqrt(np.mean(np.square(seg))) + 1e-9)
    return out


def detect_from_stems(vocals: np.ndarray, other: np.ndarray, sr: int) -> dict:
    """Gibt {'intervals', 'level_db', 'n_win', 'n_flag', 'median_other_db', 'dur',
    'ignored'} zurück."""
    win_s = settings.get("MUSIC_CUT_WINDOW_S")
    abs_db = settings.get("MUSIC_CUT_ABS_DB")
    rel_db = settings.get("MUSIC_CUT_REL_DB")
    min_s = settings.get("MUSIC_CUT_MIN_S")
    floor_db = settings.get("MUSIC_CUT_FLOOR_DB")
    pad_s = settings.get("MUSIC_CUT_PAD_S")
    v = np.asarray(vocals, dtype=np.float32)
    o = np.asarray(other, dtype=np.float32)
    if v.ndim > 1:
        v = v.mean(axis=1)
    if o.ndim > 1:
        o = o.mean(axis=1)
    n = min(len(v), len(o))
    v, o = v[:n], o[:n]
    dur = n / float(sr) if sr else 0.0
    out = {"intervals": [], "level_db": None, "n_win": 0, "n_flag": 0, "median_other_db": None,
           "dur": dur, "ignored": False}
    win = max(1, int(win_s * sr))
    n_win = int(np.ceil(n / win)) if n else 0
    if n_win < 2:
        return out
    vdb, odb = _win_db(v, n_win, win), _win_db(o, n_win, win)
    level = float(np.percentile(vdb, 90))
    floor_o = float(np.percentile(odb, 10))   # Ruhe-Boden der Nicht-Sprach-Spur dieser Datei
    flag = (odb >= level - abs_db) & (odb >= vdb - rel_db) & (odb >= floor_o + floor_db)
    out.update(level_db=level, n_win=n_win, n_flag=int(flag.sum()), median_other_db=float(np.median(odb)))
    # Läufe bilden, Lücken <= 1 Fenster überbrücken, kurze Läufe verwerfen
    runs, i = [], 0
    while i < n_win:
        if flag[i]:
            j = i
            while j < n_win and flag[j]:
                j += 1
            runs.append([i, j])
            i = j
        else:
            i += 1
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= 1:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    ivs = []
    for a, b in merged:
        s, e = a * win_s, min(b * win_s, dur)
        if e - s >= min_s:
            ivs.append((max(0.0, s - pad_s), min(dur, e + pad_s)))
    ivs = merge_intervals(ivs)
    total = sum(e - s for s, e in ivs)
    if dur > 0 and total / dur > MAX_FRACTION:
        out["ignored"] = True
        out["ignored_intervals"] = ivs
        return out
    out["intervals"] = ivs
    return out


def merge_intervals(ivs: list, gap: float = 0.0) -> list:
    ivs = sorted((float(s), float(e)) for s, e in ivs if e > s)
    out = []
    for s, e in ivs:
        if out and s <= out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def describe(name: str, res: dict) -> str:
    """Eine Logzeile je Datei (Pegel und Ergebnis zur Kalibrierung)."""
    if res.get("level_db") is None:
        line = f"[music] {name}: zu kurz für die Prüfung"
    else:
        head = (f"Sprechpegel {res['level_db']:.0f} dB, Nicht-Sprach-Spur im Median {res['median_other_db']:.0f} dB, "
                f"{res['n_flag']}/{res['n_win']} Fenster mit Musik")
        if res.get("ignored"):
            iv = res.get("ignored_intervals", [])
            line = (f"[music] {name}: {head}; WARNUNG: {sum(e - s for s, e in iv) / max(res['dur'], 1e-9) * 100:.0f}% "
                    "der Datei wären betroffen — als Fehlalarm verworfen, nichts wird ausgelassen")
        else:
            iv = res["intervals"]
            lst = ", ".join(f"{a:.1f}-{b:.1f}" for a, b in iv[:40])
            line = (f"[music] {name}: {head}; {len(iv)} Musik-Abschnitt(e) werden verworfen "
                    f"({sum(e - s for s, e in iv):.1f} s)" + (f": {lst}" if iv else "") + (" …" if len(iv) > 40 else ""))
    print(line, flush=True)
    return line


def save_cut(stem: str, intervals: list) -> None:
    d = _music_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{stem}.json").write_text(json.dumps({"intervals": [[float(s), float(e)] for s, e in intervals]}),
                                    encoding="utf-8")


def clear_cut(stem: str) -> None:
    p = _music_dir() / f"{stem}.json"
    if p.exists():
        p.unlink()


def intervals_for_file(path) -> list:
    """Verworfene Musik-Abschnitte einer verarbeiteten Datei (aus Tab 2 gespeichert).
    Ohne gespeichertes Ergebnis (Modus 'herausrechnen') -> []."""
    p = _music_dir() / f"{Path(path).stem}.json"
    try:
        if not p.exists():
            return []
        data = json.loads(p.read_text(encoding="utf-8"))
        return [(float(s), float(e)) for s, e in data.get("intervals", [])]
    except Exception as e:
        print(f"[music] {p.name}: nicht lesbar ({type(e).__name__}: {e}) — ignoriert", flush=True)
        return []
