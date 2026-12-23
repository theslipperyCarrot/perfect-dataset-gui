"""
Schnelltest auf Musik vor der UVR-Trennung (seit 0.35.1, nur One-Click mit UVR).

Problem: UVR läuft sonst über JEDE Eingangsdatei (bei Hörbüchern Stunden), obwohl Musik oft nur am Anfang
der ersten und am Ende der letzten Datei vorkommt.

Zweistufig, im Zweifel immer UVR:
 A) Billige Signalanalyse (keine Modelle, Sekunden je Datei): je 4-s-Fenster (Schritt 2 s) der Abstand zwischen lautem
    (90. Perzentil) und leisem (10. Perzentil) Pegel der 20-ms-Frames. Sprache hat Pausen -> großer Abstand
    (> PRESCREEN_MIN_DYN_DB). Eine Musikspur unter oder zwischen der Sprache füllt die Pausen -> kleiner Abstand.
    Verdächtige Fenster (und Stille ausgenommen) kommen in die Stichprobe.
 B) UVR-Stichprobe: Anfang + Ende (PRESCREEN_EDGE_S je) und die verdächtigen Stellen (±2 s), zusammen höchstens
    PRESCREEN_MAX_PROBE_S Sekunden, werden als EIN Puffer getrennt (ein Server-Aufruf). Mit der Musik-Messung aus
    music_detect wird gezählt, ob mindestens PRESCREEN_MIN_WINDOWS Fenster (je 0,5 s) Musik enthalten.
 Ergebnis je Datei: "separate" (volle Trennung) oder "skip" (Trennung entfällt; Denoise usw. laufen weiter).
 Volle Trennung auch, wenn die Stichprobe fehlschlägt, die Datei zu kurz ist oder mehr als PRESCREEN_FULL_FRAC der
 Datei in die Stichprobe müsste (dann ist gleich die ganze Trennung billiger).

Grenze: Leise Musik mitten in einer Datei, die die Pausen nicht füllt, kann unbemerkt bleiben.
"""
import numpy as np
import soundfile as sf

from modules import settings, music_detect

FRAME_S = 0.02
WIN_S = 4.0
HOP_S = 2.0
MARGIN_S = 2.0
SILENCE_DB = -55.0      # Fenster, deren lauter Pegel darunter liegt, gelten als Stille (kein Verdacht)


def frame_db(path) -> tuple:
    """Pegel (dB) je 20-ms-Frame der ganzen Datei (blockweise gelesen) und Samplerate."""
    info = sf.info(str(path))
    sr = info.samplerate
    fl = max(1, int(FRAME_S * sr))
    out, carry = [], np.zeros(0, dtype=np.float32)
    for blk in sf.blocks(str(path), blocksize=sr * 60, dtype="float32", always_2d=True):
        x = np.concatenate([carry, blk.mean(axis=1)])
        n = len(x) // fl
        if n:
            f = x[:n * fl].reshape(n, fl)
            out.append(20.0 * np.log10(np.sqrt(np.mean(f * f, axis=1)) + 1e-9))
        carry = x[n * fl:]
    return (np.concatenate(out) if out else np.zeros(0)), sr


def suspicious_windows(db: np.ndarray, min_dyn_db: float) -> list:
    """Liste (start_s, ende_s) verdächtiger Fenster (kleiner Pegelabstand, keine Stille)."""
    w, h = int(WIN_S / FRAME_S), int(HOP_S / FRAME_S)
    if len(db) < w:
        return [(0.0, len(db) * FRAME_S)] if len(db) and np.percentile(db, 90) > SILENCE_DB and \
            (np.percentile(db, 90) - np.percentile(db, 10)) < min_dyn_db else []
    from numpy.lib.stride_tricks import sliding_window_view
    wins = sliding_window_view(db, w)[::h]
    p90 = np.percentile(wins, 90, axis=1)
    p10 = np.percentile(wins, 10, axis=1)
    bad = (p90 > SILENCE_DB) & ((p90 - p10) < min_dyn_db)
    return [(i * HOP_S, i * HOP_S + WIN_S) for i in np.nonzero(bad)[0]]


def _merge(iv: list, gap: float = 0.0) -> list:
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


def plan_probe(dur_s: float, sus: list, edge_s: float, max_s: float) -> list:
    """Welche Abschnitte (start, ende) in die UVR-Stichprobe kommen: Anfang, Ende, verdächtige Stellen (±MARGIN_S).
    Überschreitet die Summe max_s, werden die verdächtigen Stellen gleichmäßig ausgedünnt (Anfang/Ende bleiben)."""
    edges = [(0.0, min(edge_s, dur_s)), (max(0.0, dur_s - edge_s), dur_s)]
    base = _merge(edges)
    base_len = sum(e - s for s, e in base)
    cand = _merge([(max(0.0, s - MARGIN_S), min(dur_s, e + MARGIN_S)) for s, e in sus])
    cand_len = sum(e - s for s, e in cand)
    room = max_s - base_len
    if cand_len > room:
        if room <= 0 or not cand:
            cand = []
        else:
            # gleichmäßig auswählen: jedes k-te Stück, bis das Budget voll ist
            step = max(1, int(np.ceil(cand_len / room)))
            pick, acc = [], 0.0
            for s, e in cand[::step]:
                if acc + (e - s) > room:
                    break
                pick.append((s, e))
                acc += e - s
            cand = pick
    return _merge(base + cand)


def probe_music(path, pieces: list, separate_buffer) -> dict:
    """Trennt die Stichprobe (ein Puffer) und misst Musik. separate_buffer(mono, sr) -> (vocals, other, sr).
    Rückgabe: {"windows": n, "ranges": [(von_s, bis_s)] in Zeit der Originaldatei, "sec": Dauer der Stichprobe}."""
    info = sf.info(str(path))
    sr = info.samplerate
    parts, origin = [], []
    for s, e in pieces:
        a, b = int(s * sr), int(e * sr)
        x, _ = sf.read(str(path), start=a, stop=b, dtype="float32", always_2d=True)
        parts.append(x.mean(axis=1))
        origin.append((s, len(parts[-1]) / sr))
    buf = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    voc, oth, rsr = separate_buffer(buf, sr)
    meas = music_detect.measure_stems(voc, oth, rsr)
    flag = music_detect.flag_windows(meas) if music_detect.has_stems(oth) else np.zeros(0, dtype=bool)
    win_s = meas["win_s"]
    ranges, pos = [], 0.0
    # Fensterindex -> Originalzeit
    bounds, t = [], 0.0
    for s, d in origin:
        bounds.append((t, t + d, s))
        t += d
    for i in np.nonzero(flag)[0]:
        wt = i * win_s
        for a, b, s in bounds:
            if a <= wt < b:
                ranges.append((s + (wt - a), s + (wt - a) + win_s))
                break
    return {"windows": int(flag.sum()), "ranges": _merge(ranges, gap=win_s), "sec": t}


def _fmt(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def screen_file(path, separate_buffer) -> dict:
    """Entscheidung für eine Datei. Rückgabe: {"decision": "separate"|"skip", "text": Logzeile, ...}."""
    name = getattr(path, "name", str(path))
    try:
        db, sr = frame_db(path)
        dur = len(db) * FRAME_S
        if dur < 30.0:
            return {"decision": "separate", "text": f"{name}: kurz ({dur:.0f} s) — volle Trennung"}
        sus = suspicious_windows(db, float(settings.get("PRESCREEN_MIN_DYN_DB")))
        pieces = plan_probe(dur, sus, float(settings.get("PRESCREEN_EDGE_S")), float(settings.get("PRESCREEN_MAX_PROBE_S")))
        sus_s = sum(e - s for s, e in _merge(sus))
        need = sum(e - s for s, e in pieces)
        if need / dur >= float(settings.get("PRESCREEN_FULL_FRAC")) or sus_s / dur >= float(settings.get("PRESCREEN_FULL_FRAC")):
            return {"decision": "separate", "text": f"{name}: {sus_s / dur * 100:.0f} % der Datei verdächtig — volle Trennung (Stichprobe lohnt nicht)"}
        res = probe_music(path, pieces, separate_buffer)
        sus_txt = f"{len(_merge(sus))} verdächtige Stelle(n) ({sus_s:.0f} s)"
        if res["windows"] >= int(settings.get("PRESCREEN_MIN_WINDOWS")):
            rng = ", ".join(f"{_fmt(a)}–{_fmt(b)}" for a, b in res["ranges"][:6]) + (" …" if len(res["ranges"]) > 6 else "")
            return {"decision": "separate", "ranges": res["ranges"],
                    "text": f"{name}: Musik gefunden ({rng}); Stichprobe {res['sec']:.0f} s von {dur:.0f} s, {sus_txt} — volle Trennung"}
        return {"decision": "skip",
                "text": f"{name}: keine Musik in der Stichprobe ({res['sec']:.0f} s von {dur:.0f} s geprüft, {sus_txt}) — Trennung übersprungen"}
    except Exception as e:
        return {"decision": "separate", "text": f"{name}: Schnelltest fehlgeschlagen ({type(e).__name__}: {e}) — volle Trennung"}


def screen_files(paths: list, separate_buffer=None, progress_cb=None) -> dict:
    """{Dateiname: "separate"|"skip"} plus Logzeilen. Gibt (decisions, lines) zurück."""
    if separate_buffer is None:
        from modules.uvr_separation import separate_buffer as separate_buffer
    decisions, lines = {}, []
    for i, p in enumerate(paths, start=1):
        r = screen_file(p, separate_buffer)
        decisions[p.name] = r["decision"]
        line = f"[prescreen] {r['text']}"
        print(line, flush=True)
        lines.append(line)
        if progress_cb:
            progress_cb(i, len(paths), p.name)
    n_skip = sum(1 for v in decisions.values() if v == "skip")
    summ = f"Musik-Schnelltest: {len(paths) - n_skip} von {len(paths)} Datei(en) werden getrennt, {n_skip} übersprungen."
    print(f"[prescreen] {summ}", flush=True)
    return decisions, [summ] + lines
