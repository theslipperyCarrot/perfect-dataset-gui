"""
Tonhöhen-/Pegel-Prüfung der fertigen Clips auf Fremdstimmen (seit 0.33.2).

Warum: Die Einbettungs-Prüfung (clip_speaker) kann sehr kurze, leise Einwürfe (0,25–1 s) nicht
zuverlässig von der Zielstimme trennen (Praxistest 0.33.0: Zielfenster erreichen nur ~0,5
Ähnlichkeit, ein 0,4-s-„Ja“ bei −15 dB geht unter). Der Grundton (F0) ist dafür ein deutlich
schärferes Merkmal, wenn die Stimmen verschieden hoch sind (z. B. Frau ~200 Hz, Mann ~90–115 Hz).

Verfahren: F0 je 10 ms (librosa.pyin, 60–450 Hz). Referenz-F0 der Zielstimme = Median der
Clip-Mediane über alle Clips derselben Quelldatei (robust gegen einzelne Fremdstimmen).
Stimmhafte Frames, deren F0 mehr als CLIPPITCH_SEMITONES Halbtöne von der Referenz abweicht,
werden zu Abschnitten zusammengefasst (Lücken bis 0,1 s überbrückt); ein Abschnitt zählt ab
CLIPPITCH_MIN_S. Liegt er (fast) am Clip-Rand (CLIPPITCH_EDGE_S), ist er "start"/"end" und kürzbar,
sonst "mid". Der Schnitt liegt an der leisesten Stelle zwischen Fremd- und Zielstimme.

Grenzen (ehrlich): hilft nur, wenn die Stimmen sich im Grundton unterscheiden; Knarrstimme /
Oktavfehler der F0-Schätzung am Satzende können falschen Alarm geben (daher Mindestlänge).
Alle Werte nicht an echten Daten kalibriert — das Log nennt je Abschnitt Hz, Halbtöne und Pegel.
"""
import numpy as np

from modules import settings

SR = 16000
HOP_S = 0.01
FMIN, FMAX = 60.0, 450.0
GAP_S = 0.10          # Lücken (stimmlose Laute, Atem) bis zu dieser Länge überbrücken
MIN_VOICED_FRAMES = 12  # mindestens so viele abweichende stimmhafte Frames im Abschnitt


def track(audio16: np.ndarray) -> dict:
    """F0-Verlauf und Pegel eines 16-kHz-Clips: {"f0": Hz (nan = stimmlos), "db": Pegel/Frame, "total": s}."""
    import librosa
    y = np.asarray(audio16, np.float32)
    hop = int(SR * HOP_S)
    f0, voiced, _p = librosa.pyin(y, fmin=FMIN, fmax=FMAX, sr=SR, frame_length=1024, hop_length=hop)
    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=hop)[0]
    db = 20 * np.log10(rms + 1e-6)
    n = min(len(f0), len(db))
    f0 = np.where(voiced[:n], f0[:n], np.nan)
    return {"f0": f0, "db": db[:n], "total": len(y) / SR}


def clip_f0(tr: dict):
    """Typischer Grundton eines Clips (Median der stimmhaften Frames in der lauteren Hälfte) oder None."""
    f0, db = tr["f0"], tr["db"]
    m = ~np.isnan(f0)
    if m.sum() < 15:
        return None
    thr = np.median(db[m])
    loud = m & (db >= thr)
    if loud.sum() < 8:
        loud = m
    return float(np.median(f0[loud]))


def reference_f0(values) -> "float | None":
    """Referenz-Grundton einer Quelldatei aus den Clip-Medianen (None, wenn zu wenige)."""
    v = [x for x in values if x]
    if len(v) < 3:
        return None
    return float(np.median(v))


def evaluate(tr: dict, ref_hz: float, semitones: float = None, min_s: float = None, edge_s: float = None,
             max_trim_s: float = None, min_keep_s: float = None, up_semitones: float = None,
             min_rel_db: float = None) -> dict:
    """Findet Abschnitte mit abweichender Tonhöhe. Ergebnis wie clip_speaker.evaluate (status, trim_start,
    trim_end, foreign_s) plus "segments": [{"t0","t1","hz","st","rel_db"}]."""
    if semitones is None:
        semitones = float(settings.get("CLIPPITCH_SEMITONES"))
    if min_s is None:
        min_s = float(settings.get("CLIPPITCH_MIN_S"))
    if edge_s is None:
        edge_s = float(settings.get("CLIPPITCH_EDGE_S"))
    if up_semitones is None:
        up_semitones = float(settings.get("CLIPPITCH_UP_SEMITONES"))
    if min_rel_db is None:
        min_rel_db = float(settings.get("CLIPPITCH_MIN_REL_DB"))
    # Nach OBEN weicht auch die Zielstimme selbst oft ab (Ausrufe, Lachen: bei Eva 340–420 Hz = +9…+12 Halbtöne);
    # bei hoher Zielstimme (>= 160 Hz) gilt deshalb ein größerer Abstand. Bei tiefer Zielstimme (Mann) bleibt es
    # symmetrisch, weil eine Frauenstimme dort genau etwa eine Oktave höher liegt.
    if ref_hz < 160.0:
        up_semitones = semitones
    if max_trim_s is None:
        max_trim_s = float(settings.get("CLIPCHECK_MAX_TRIM_S"))
    if min_keep_s is None:
        min_keep_s = float(settings.get("CLIPCHECK_MIN_KEEP_S"))
    f0, db, total = tr["f0"], tr["db"], tr["total"]
    rec = {"status": "ok", "foreign_s": 0.0, "trim_start": None, "trim_end": None, "segments": []}
    n = len(f0)
    voiced = ~np.isnan(f0)
    if n == 0 or not voiced.any() or not ref_hz:
        return rec
    st = np.full(n, np.nan)
    st[voiced] = 12.0 * np.log2(f0[voiced] / ref_hz)
    dev = voiced & ((st < -semitones) | (st > up_semitones)) & (db > -60.0)      # abweichend und nicht praktisch still
    tgt = voiced & ~dev                                         # Zielstimmen-Frames
    if not dev.any():
        return rec
    # Abschnitte: aufeinanderfolgende abweichende Frames, Lücken bis GAP_S überbrückt
    idx = np.where(dev)[0]
    gap = int(GAP_S / HOP_S)
    segs = []
    s = p = idx[0]
    cnt = 1
    for i in idx[1:]:
        # Ein Zielstimmen-Frame dazwischen beendet den Abschnitt (sonst würde Eva+Gast verschmelzen)
        if i - p <= gap and not tgt[p + 1:i].any():
            p = i
            cnt += 1
        else:
            segs.append((s, p, cnt))
            s = p = i
            cnt = 1
    segs.append((s, p, cnt))
    # Abschnitte verschmelzen, wenn dazwischen kaum Zielstimme liegt (< 0,08 s stimmhaft), z. B. Anfang + stimmloser Laut
    merged = [list(segs[0])]
    for a, b, c in segs[1:]:
        if int(tgt[merged[-1][1] + 1:a].sum()) < 8:
            merged[-1][1] = b
            merged[-1][2] += c
        else:
            merged.append([a, b, c])
    segs = [tuple(m) for m in merged]
    voiced_db = db[voiced & ~dev]
    ref_db = float(np.median(voiced_db)) if len(voiced_db) else float(np.median(db[voiced]))
    keep = []
    for a, b, c in segs:
        t0, t1 = a * HOP_S, (b + 1) * HOP_S
        if c < MIN_VOICED_FRAMES or (t1 - t0) < min_s:
            continue
        hz_med = float(np.median(f0[a:b + 1][dev[a:b + 1]]))
        if hz_med <= FMIN * 1.1:           # an der Untergrenze der F0-Suche festgeklebt: Brummen/Rauschen, keine Stimme
            continue
        if float(np.median(db[a:b + 1])) - ref_db < min_rel_db:   # viel leiser als die Zielstimme: nicht mitgeschrieben/hörbar
            continue
        seg_st = float(np.median(st[a:b + 1][dev[a:b + 1]]))
        keep.append({"a": a, "b": b, "t0": round(t0, 3), "t1": round(t1, 3),
                     "hz": round(float(np.median(f0[a:b + 1][dev[a:b + 1]])), 1),
                     "st": round(seg_st, 1),
                     "rel_db": round(float(np.median(db[a:b + 1])) - ref_db, 1)})
    if not keep:
        return rec
    rec["foreign_s"] = round(sum(k["t1"] - k["t0"] for k in keep), 2)

    def _quietest(lo, hi):
        lo, hi = max(0, int(lo / HOP_S)), min(n, max(int(hi / HOP_S), int(lo / HOP_S) + 1))
        seg = db[lo:hi]
        return float((lo + int(np.argmin(seg))) * HOP_S) if len(seg) else None

    lead = trail = None
    mid = False
    for k in keep:
        if k["t0"] <= edge_s:
            lead = k
        elif k["t1"] >= total - edge_s:
            trail = k
        else:
            mid = True
    ts = te = None
    if lead is not None:
        nxt = np.where(tgt[lead["b"] + 1:])[0]
        if len(nxt):
            ts = _quietest(lead["t1"], (lead["b"] + 1 + int(nxt[0])) * HOP_S)
    if trail is not None:
        prv = np.where(tgt[:trail["a"]])[0]
        if len(prv):
            te = _quietest((int(prv[-1]) + 1) * HOP_S, trail["t0"])
    if lead is not None and trail is not None:
        rec["status"] = "both"
    elif lead is not None:
        rec["status"] = "start"
    elif trail is not None:
        rec["status"] = "end"
    else:
        rec["status"] = "mid"
    if mid:
        if rec["status"] != "mid":
            rec["mid"] = True
        # längsten sauberen Abschnitt zwischen allen Fremd-Abschnitten behalten (Schnitt jeweils an der leisesten Stelle)
        cuts = []
        for k in keep:
            cl = 0.0 if k["t0"] <= 0.05 else (_quietest(max(0.0, k["t0"] - 0.3), k["t0"]) or k["t0"])
            cr = total if k["t1"] >= total - 0.05 else (_quietest(k["t1"], min(total, k["t1"] + 0.3)) or k["t1"])
            cuts.append((cl, cr))
        cuts.sort()
        merged_c = [list(cuts[0])]
        for cl, cr in cuts[1:]:
            if cl <= merged_c[-1][1]:
                merged_c[-1][1] = max(merged_c[-1][1], cr)
            else:
                merged_c.append([cl, cr])
        stretches, pos = [], 0.0
        for cl, cr in merged_c:
            if cl - pos > 0.01:
                stretches.append((pos, cl))
            pos = max(pos, cr)
        if total - pos > 0.01:
            stretches.append((pos, total))
        if stretches:
            bs, be = max(stretches, key=lambda x: x[1] - x[0])
            ts = bs if bs > 0.01 else None
            te = be if be < total - 0.01 else None
        else:
            ts = te = None
    new_s = ts if ts is not None else 0.0
    new_e = te if te is not None else total
    removed = new_s + (total - new_e)
    if (ts is not None or te is not None) and new_e > new_s and removed <= max_trim_s and (new_e - new_s) >= min_keep_s:
        rec["trim_start"] = None if ts is None else round(ts, 3)
        rec["trim_end"] = None if te is None else round(te, 3)
    rec["segments"] = [{k: v for k, v in s_.items() if k not in ("a", "b")} for s_ in keep]
    return rec
