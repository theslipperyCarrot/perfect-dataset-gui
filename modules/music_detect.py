"""
Musik-Reste erkennen (seit 0.31.0) — ersetzt den alten Modus "Abschnitte mit
Musik komplett herausschneiden".

Warum neu: Der alte Modus verglich die Energie der "Musik-Spur" des Trenners mit
der Sprachspur. Musik, die der Trenner in die Sprachspur durchlässt (genau das
Problem), ist dort unsichtbar -> es blieb Sprache MIT Musik, nur die reinen
Musikstellen fehlten. Außerdem wurde in Ein-Sekunden-Stücken ohne Rücksicht auf
Wörter geschnitten und die Zeitachse verschoben.

Jetzt wird direkt in der FERTIGEN Sprachspur gemessen, ob sie sauber ist:
Saubere Sprache hat immer wieder echte Pausen, in denen der Pegel weit unter
den Sprechpegel fällt. Liegt unter Musik der Pegel dauerhaft hoch, gibt es
"keine echte Pause" — das ist genau das Kriterium. Ein Abschnitt gilt als
Musik, wenn er mindestens MUSIC_DETECT_MIN_S lang ist, ohne dass der Pegel auch
nur MUSIC_DETECT_DIP_S lang unter (Sprechpegel - MUSIC_DETECT_FLOOR_REL_DB)
fällt.

Das Audio wird NICHT verändert. Die Abschnitte werden wie fremde Sprecher
behandelt (speaker_select.foreign_for_file): Tab 3 lässt dort Wörter/Clips weg,
der Export "ungeschnitten" lässt sie aus. Reine numpy-Funktionen.
"""
import numpy as np

from modules import pause_detect, settings

_CACHE = {}


def detect(audio: np.ndarray, sr: int, floor_rel_db: float = None, min_s: float = None,
           dip_s: float = None, max_fraction: float = 0.6) -> dict:
    """Gibt {'intervals': [(s, e), ...], 'level_db', 'floor_db', 'thr_db', 'dur',
    'ignored': bool} zurück. `ignored` = Erkennung wurde verworfen, weil sie
    über `max_fraction` der Datei betraf (vermutlich Fehlalarm, z.B. eine
    Aufnahme ohne echte Pausen)."""
    if floor_rel_db is None:
        floor_rel_db = settings.get("MUSIC_DETECT_FLOOR_REL_DB")
    if min_s is None:
        min_s = settings.get("MUSIC_DETECT_MIN_S")
    if dip_s is None:
        dip_s = settings.get("MUSIC_DETECT_DIP_S")
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    dur = len(audio) / float(sr) if sr else 0.0
    out = {"intervals": [], "level_db": None, "floor_db": None, "thr_db": None, "dur": dur, "ignored": False}
    if dur < min_s:
        return out
    env_db, hop_s = pause_detect.envelope_db(audio, sr)
    level = float(np.percentile(env_db, 90))
    floor = float(np.percentile(env_db, 3))
    # Mindestens so weit über dem Rauschboden, damit eine rauscharme Datei
    # nicht schon wegen normalen Wortlücken auffällt.
    thr = max(level - floor_rel_db, floor + 15.0)
    out.update(level_db=level, floor_db=floor, thr_db=thr)
    below = env_db < thr
    min_dip = max(1, int(round(dip_s / hop_s)))
    # echte Einbrüche = Läufe unter der Schwelle von mindestens dip_s
    dips = []
    n = len(below)
    i = 0
    while i < n:
        if below[i]:
            j = i
            while j < n and below[j]:
                j += 1
            if j - i >= min_dip:
                dips.append((i, j))
            i = j
        else:
            i += 1
    edges = [0] + [x for d in dips for x in d] + [n]
    # zwischen zwei Einbrüchen (und Dateianfang/-ende) liegen die Abschnitte ohne echte Pause
    intervals = []
    for k in range(0, len(edges) - 1, 2):
        a, b = edges[k], edges[k + 1]
        if (b - a) * hop_s >= min_s:
            intervals.append((a * hop_s, min(b * hop_s, dur)))
    total = sum(e - s for s, e in intervals)
    if dur > 0 and total / dur > max_fraction:
        out["ignored"] = True
        out["ignored_intervals"] = intervals
        return out
    out["intervals"] = intervals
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


def intervals_for_file(path, log: bool = False) -> list:
    """Musik-Abschnitte einer verarbeiteten Datei (mit Cache je Datei/Änderungszeit/
    Einstellungen). Gibt [] zurück, wenn die Erkennung ausgeschaltet ist."""
    from pathlib import Path
    import soundfile as sf
    path = Path(path)
    try:
        if int(settings.get("MUSIC_DETECT_ENABLED")) != 1 or not path.exists():
            return []
        key = (str(path), path.stat().st_mtime_ns, settings.get("MUSIC_DETECT_FLOOR_REL_DB"),
               settings.get("MUSIC_DETECT_MIN_S"), settings.get("MUSIC_DETECT_DIP_S"))
        res = _CACHE.get(key)
        if res is None:
            audio, sr = sf.read(str(path))
            res = detect(audio, sr)
            _CACHE.clear()
            _CACHE[key] = res
            log = True
        if log:
            describe(path.name, res)
        return list(res["intervals"])
    except Exception as e:
        print(f"[music] {path.name}: Erkennung fehlgeschlagen ({type(e).__name__}: {e}) — ignoriert", flush=True)
        return []


def describe(name: str, res: dict) -> str:
    """Eine Logzeile je Datei (zur Kalibrierung der Schwellen)."""
    if res.get("level_db") is None:
        line = f"[music] {name}: zu kurz für die Prüfung"
    else:
        head = (f"Sprechpegel {res['level_db']:.0f} dB, Rauschboden {res['floor_db']:.0f} dB, "
                f"Schwelle {res['thr_db']:.0f} dB")
        if res.get("ignored"):
            iv = res.get("ignored_intervals", [])
            line = (f"[music] {name}: {head}; WARNUNG: {len(iv)} Abschnitt(e) ohne echte Pause würden "
                    f"{sum(e - s for s, e in iv) / max(res['dur'], 1e-9) * 100:.0f}% der Datei betreffen — "
                    "als Fehlalarm verworfen, nichts wird ausgelassen")
        else:
            iv = res["intervals"]
            lst = ", ".join(f"{a:.1f}-{b:.1f}" for a, b in iv[:40])
            line = (f"[music] {name}: {head}; {len(iv)} Musik-Abschnitt(e) ohne echte Pause "
                    f"({sum(e - s for s, e in iv):.1f} s)" + (f": {lst}" if iv else "")
                    + (" …" if len(iv) > 40 else ""))
    print(line, flush=True)
    return line
