"""
Sprecher-Feinprüfung der fertigen Clips (seit 0.33.0).

Hintergrund (Praxistest One-Click, Gespräch mit zwei Sprechern): Die Sprecher-Analyse
je Datei arbeitet mit 1,5-s-Fenstern und glättet über mehrere Fenster. Kurze Einwürfe
der zweiten Stimme (0,25–1 s, meist an den Clip-Rändern, wo der Sprecher wechselt) gehen
darin unter. Whisper schreibt die Einwürfe zudem mit, der Round-Trip-Score merkt davon
nichts.

Diese Prüfung läuft NACH dem Schneiden auf jedem Clip: kurze Fenster (CLIPCHECK_WINDOW_S,
Schritt CLIPCHECK_HOP_S) werden mit dem Fingerabdruck der Zielstimme DIESER Quelldatei
verglichen (speaker_select.save_self_centroid — aus der gewählten Zielgruppe selbst, nicht
aus dem kurzen Referenz-Clip). Fenster unter CLIPCHECK_MIN_SIM gelten als fremd.

Ergebnis je Clip (clipcheck.json im Lauf-Ordner):
  status  "ok" | "start" | "end" | "both" | "mid" | "all"
  trim_start / trim_end  Schnittpunkte (Sekunden im Clip), wenn die Fremdstimme nur am Rand
                         liegt und der Rest lang genug bleibt — die schneidet der automatische
                         Neu-Zuschnitt (modules/reclip.py) heraus.
Nur markieren passiert hier; geschnitten wird erst im Neu-Zuschnitt (Knopf in Tab 4 /
One-Click). Alle Werte sind Erstwerte, nicht an echten Daten kalibriert — das Log nennt je
Clip den kleinsten Wert und die Gesamtverteilung.
"""
import json
from pathlib import Path

import numpy as np

import config
from modules import settings, speaker_select

STATUS_LABEL = {"start": "👤A", "end": "👤E", "both": "👤AE", "mid": "👤M", "all": "👤!"}


def _sidecar() -> Path:
    return Path(config.CURRENT_RUN_DIR) / "speakers" / "clipcheck.json"


def clip_sig(clip_path: Path) -> str:
    try:
        st = Path(clip_path).stat()
        return f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return "none"


def load_flags() -> dict:
    p = _sidecar()
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_flags(flags: dict) -> None:
    p = _sidecar()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(flags, ensure_ascii=False, indent=1), encoding="utf-8")


def flag_for(entry, flags: dict = None):
    """Prüf-Ergebnis des Clips, wenn es zur aktuellen Clip-Datei passt (sonst None = veraltet/ungeprüft)."""
    if flags is None:
        flags = load_flags()
    rec = flags.get(entry.clip_filename)
    if not rec:
        return None
    if rec.get("sig") != clip_sig(config.SEGMENTS_DIR / entry.clip_filename):
        return None
    return rec


def is_foreign(rec) -> bool:
    return bool(rec) and rec.get("status", "ok") != "ok"


def label(entry, flags: dict = None) -> str:
    rec = flag_for(entry, flags)
    return STATUS_LABEL.get(rec.get("status"), "") if rec else ""


def describe(rec) -> str:
    """Text für Gründe-Liste (Export, pruefliste.csv)."""
    names = {"start": "am Anfang", "end": "am Ende", "both": "an Anfang und Ende",
             "mid": "mitten im Clip", "all": "im ganzen Clip"}
    pos = names.get(rec.get("status"), "")
    if rec.get("by") == "pitch" and rec.get("pitch"):
        sg = rec["pitch"][0]
        return f"Fremdstimme {pos} (Tonhöhe {sg['hz']:.0f} Hz statt {rec.get('ref_hz', 0):.0f} Hz)".replace("  ", " ")
    return f"Fremdstimme {pos} (min. Ähnlichkeit {rec.get('min') or 0:.2f})".replace("  ", " ")


# ---------------------------------------------------------------------
# Reine Auswertung (ohne Modell, testbar)
# ---------------------------------------------------------------------
def evaluate(starts, sims, valid, total_s: float, win_s: float, env_db=None, hop_t: float = 0.01,
             min_sim: float = None, max_trim_s: float = None, min_keep_s: float = None) -> dict:
    """Wertet Fenster-Ähnlichkeiten aus. starts/sims/valid: je Fenster. Gibt das Ergebnis-Dict zurück."""
    if min_sim is None:
        min_sim = float(settings.get("CLIPCHECK_MIN_SIM"))
    if max_trim_s is None:
        max_trim_s = float(settings.get("CLIPCHECK_MAX_TRIM_S"))
    if min_keep_s is None:
        min_keep_s = float(settings.get("CLIPCHECK_MIN_KEEP_S"))
    starts = np.asarray(starts, float)
    sims = np.asarray(sims, float)
    valid = np.asarray(valid, bool)
    idx = np.where(valid)[0]
    rec = {"status": "ok", "min": None, "median": None, "foreign_s": 0.0, "trim_start": None, "trim_end": None, "n": int(len(idx))}
    if len(idx) == 0:
        return rec
    v_sims = sims[idx]
    rec["min"] = round(float(v_sims.min()), 3)
    rec["median"] = round(float(np.median(v_sims)), 3)
    bad = v_sims < min_sim
    if not bad.any():
        return rec
    # Länge der fremden Abschnitte (Fenster-Überdeckung)
    cover = np.zeros(int(total_s * 100) + 2, bool)
    for j in np.where(bad)[0]:
        s = starts[idx[j]]
        cover[int(s * 100):int((s + win_s) * 100) + 1] = True
    rec["foreign_s"] = round(float(cover.sum() / 100.0), 2)
    if bad.all():
        rec["status"] = "all"
        return rec
    n = len(idx)
    # führender / abschließender Lauf fremder Fenster
    k0 = 0
    while k0 < n and bad[k0]:
        k0 += 1
    k1 = 0
    while k1 < n and bad[n - 1 - k1]:
        k1 += 1
    # fremde Fenster mitten im Clip: mindestens 2 aufeinanderfolgende (einzelne Ausreißer ignorieren)
    inner = bad[k0:n - k1] if (n - k1) > k0 else np.array([], bool)
    mid = False
    run = 0
    for b in inner:
        run = run + 1 if b else 0
        if run >= 2:
            mid = True
            break

    def _cut(lo, hi):
        """Leiseste Stelle zwischen lo und hi (Sekunden) — dort ist eine Pause/ein Sprecherwechsel."""
        lo, hi = max(0.0, min(lo, hi)), min(total_s, max(lo, hi))
        if env_db is not None and hi > lo:
            i0, i1 = int(lo / hop_t), max(int(hi / hop_t), int(lo / hop_t) + 1)
            seg = np.asarray(env_db[i0:i1])
            if len(seg):
                return float((i0 + int(np.argmin(seg))) * hop_t)
        return float((lo + hi) / 2.0)

    ts = te = None
    if k0 > 0 and k0 < n:
        last_bad = starts[idx[k0 - 1]]
        first_ok = starts[idx[k0]]
        ts = _cut(first_ok, last_bad + win_s)
    if k1 > 0 and k1 < n:
        first_bad = starts[idx[n - k1]]
        last_ok_end = starts[idx[n - k1 - 1]] + win_s
        te = _cut(first_bad, last_ok_end)
    if ts is not None and te is not None and te <= ts:
        ts = te = None
    if k0 > 0 and k1 > 0:
        rec["status"] = "both"
    elif k0 > 0:
        rec["status"] = "start"
    elif k1 > 0:
        rec["status"] = "end"
    elif mid:
        rec["status"] = "mid"
    else:
        return rec  # nur einzelne Ausreißer-Fenster
    if mid and rec["status"] in ("start", "end", "both"):
        ts = te = None          # zusätzlich Fremdstimme mitten im Clip: nicht automatisch kürzen, sondern prüfen lassen
        rec["mid"] = True
    # Kürzen nur, wenn wenig weggenommen wird und genug übrig bleibt
    new_s = ts if ts is not None else 0.0
    new_e = te if te is not None else total_s
    removed = (new_s - 0.0) + (total_s - new_e)
    if (ts is not None or te is not None) and removed <= max_trim_s and (new_e - new_s) >= min_keep_s:
        rec["trim_start"] = None if ts is None else round(ts, 3)
        rec["trim_end"] = None if te is None else round(te, 3)
    return rec


# ---------------------------------------------------------------------
# Modell-Teil
# ---------------------------------------------------------------------
def analyze_clip_audio(audio16: np.ndarray, centroid: np.ndarray, embed=None) -> dict:
    """Fenster-Ähnlichkeiten eines Clips (16 kHz) zum Fingerabdruck und Auswertung."""
    win_s = float(settings.get("CLIPCHECK_WINDOW_S"))
    hop_s = float(settings.get("CLIPCHECK_HOP_S"))
    embed = embed or speaker_select.embed_batch
    total = len(audio16) / speaker_select.SR
    starts, frac, env_db, hop_t, _thr = speaker_select.make_windows(audio16, win_s, hop_s)
    # letztes Fenster bündig ans Clip-Ende legen (sonst bleibt bis zu hop_s Rest ungeprüft)
    if total > win_s and starts[-1] + win_s < total - 0.02:
        starts = np.append(starts, total - win_s)
        i0, i1 = int((total - win_s) / hop_t), max(int(total / hop_t), 1)
        spch = (env_db >= _thr)[i0:i1]
        frac = np.append(frac, float(spch.mean()) if len(spch) else 0.0)
    valid = frac >= float(settings.get("CLIPCHECK_MIN_SPEECH"))
    wlen = int(win_s * speaker_select.SR)
    waves = np.zeros((len(starts), wlen), np.float32)
    for j, t0 in enumerate(starts):
        i0 = int(t0 * speaker_select.SR)
        chunk = audio16[i0:i0 + wlen]
        waves[j, :len(chunk)] = chunk
    emb = embed(waves) if len(waves) else np.zeros((0, len(centroid)), np.float32)
    sims = emb @ centroid if len(emb) else np.zeros(0)
    rec = evaluate(starts, sims, valid, total, win_s, env_db=env_db, hop_t=hop_t)
    rec["total_s"] = round(total, 3)
    return rec


def centroid_for_source(source_file: str):
    """Fingerabdruck der Zielstimme für eine Quelldatei: eigener (aus der gewählten Zielgruppe),
    sonst die gemerkte Zielstimme, sonst None (= keine Prüfung möglich)."""
    c = speaker_select.load_self_centroid(Path(source_file).stem)
    if c is not None:
        return c, "datei"
    c = speaker_select.load_target_centroid()
    if c is not None:
        return c, "referenz"
    return None, None


def check_all(entries, only_pending: bool = True, progress_cb=None, embed=None, loader=None, f0_tracker=None) -> dict:
    """Prüft Clips und schreibt clipcheck.json. only_pending: nur neue/geänderte Clips.
    Zwei Verfahren (seit 0.33.2): Tonhöhe/Pegel (modules/clip_pitch.py, CLIPPITCH_ENABLED) und die
    Stimm-Einbettung (CLIPCHECK_EMBED, braucht eine Zielstimme). Gibt
    {"checked", "flagged", "no_voice", "todo"} zurück. Das Stimm-Modell wird danach freigegeben."""
    from modules import clip_pitch
    flags = load_flags()
    known = {e.clip_filename for e in entries}
    flags = {k: v for k, v in flags.items() if k in known}      # gelöschte Clips aufräumen
    todo = [e for e in entries if not (only_pending and flag_for(e, flags) is not None)]
    loader = loader or speaker_select.load_audio_16k
    use_pitch = int(settings.get("CLIPPITCH_ENABLED")) == 1
    use_embed = int(settings.get("CLIPCHECK_EMBED")) == 1
    f0_tracker = f0_tracker or clip_pitch.track
    checked = flagged = no_voice = trimmable = 0
    mins = []
    audio_cache = {}
    tracks = {}
    try:
        # --- Durchgang 1: Tonhöhen-Verlauf je Clip, Referenz-Grundton je Quelldatei -------------
        if use_pitch:
            for i, e in enumerate(todo, start=1):
                clip = Path(config.SEGMENTS_DIR) / e.clip_filename
                if not clip.exists():
                    continue
                try:
                    tr = f0_tracker(loader(clip))
                except Exception as ex:
                    print(f"[clipcheck] {e.id}: Tonhöhe fehlgeschlagen ({type(ex).__name__}: {ex})", flush=True)
                    continue
                tracks[e.clip_filename] = tr
                if progress_cb and (i % 10 == 0 or i == len(todo)):
                    progress_cb(i, len(todo) * 2)
        f0_by_file = {}
        for fn, rec in flags.items():
            if rec.get("f0"):
                f0_by_file.setdefault(rec.get("src", ""), []).append(rec["f0"])
        for e in todo:
            tr = tracks.get(e.clip_filename)
            if tr is not None:
                v = clip_pitch.clip_f0(tr)
                if v:
                    f0_by_file.setdefault(e.source_file, []).append(v)
        refs = {src: clip_pitch.reference_f0(v) for src, v in f0_by_file.items()}
        for src, r in refs.items():
            if r:
                print(f"[clipcheck] Referenz-Grundton {src}: {r:.0f} Hz (aus {len(f0_by_file[src])} Clips)", flush=True)
        # --- Durchgang 2: Auswertung ---------------------------------------------------------
        for i, e in enumerate(todo, start=1):
            clip = Path(config.SEGMENTS_DIR) / e.clip_filename
            if not clip.exists():
                continue
            rec = {"status": "ok", "min": None, "median": None, "foreign_s": 0.0, "trim_start": None, "trim_end": None}
            tr = tracks.get(e.clip_filename)
            ref_hz = refs.get(e.source_file)
            info = ""
            if use_embed:
                cent, kind = centroid_for_source(e.source_file)
                if cent is None:
                    no_voice += 1
                else:
                    try:
                        rec = analyze_clip_audio(loader(clip), cent, embed=embed)
                        rec["ref"] = kind
                    except Exception as ex:
                        print(f"[clipcheck] {e.id}: Fehler {type(ex).__name__}: {ex}", flush=True)
            if tr is not None:
                rec["f0"] = clip_pitch.clip_f0(tr)
                if ref_hz:
                    prec = clip_pitch.evaluate(tr, ref_hz)
                    rec["ref_hz"] = round(ref_hz, 1)
                    if prec["segments"]:
                        rec["pitch"] = prec["segments"]
                        info = "; Tonhöhe: " + ", ".join(
                            f"{sg['t0']:.2f}-{sg['t1']:.2f} s {sg['hz']:.0f} Hz ({sg['st']:+.0f} st, Pegel {sg['rel_db']:+.0f} dB)"
                            for sg in prec["segments"])
                    if prec["status"] != "ok" and (rec["status"] == "ok" or
                                                   (rec.get("trim_start") is None and rec.get("trim_end") is None)):
                        rec.update({"status": prec["status"], "foreign_s": max(rec.get("foreign_s", 0), prec["foreign_s"]),
                                    "trim_start": prec["trim_start"], "trim_end": prec["trim_end"], "by": "pitch"})
            rec["sig"] = clip_sig(clip)
            rec["src"] = e.source_file
            flags[e.clip_filename] = rec
            checked += 1
            if rec.get("min") is not None:
                mins.append(rec["min"])
            if rec["status"] != "ok":
                flagged += 1
                if rec.get("trim_start") is not None or rec.get("trim_end") is not None:
                    trimmable += 1
                tcut = ""
                if rec.get("trim_start") is not None or rec.get("trim_end") is not None:
                    tcut = f", Schnitt {rec.get('trim_start')}–{rec.get('trim_end')}"
                mn = "" if rec.get("min") is None else f", min {rec['min']:.2f}, Median {rec['median']:.2f}"
                print(f"[clipcheck] {e.id}: Fremdstimme ({rec['status']}{', Tonhöhe' if rec.get('by') == 'pitch' else ''})"
                      f"{mn}, fremd {rec['foreign_s']:.2f} s{tcut}{info}", flush=True)
            if progress_cb and (i % 10 == 0 or i == len(todo)):
                progress_cb(len(todo) + i, len(todo) * 2)
            if checked % 25 == 0:
                save_flags(flags)
    finally:
        save_flags(flags)
        try:
            speaker_select.release_model()
        except Exception:
            pass
    if mins:
        q = np.percentile(mins, [5, 25, 50, 75])
        print(f"[clipcheck] Einbettung: kleinster Fensterwert je Clip: 5%={q[0]:.2f} 25%={q[1]:.2f} "
              f"Median={q[2]:.2f} 75%={q[3]:.2f} (Schwelle {float(settings.get('CLIPCHECK_MIN_SIM')):.2f})", flush=True)
    print(f"[clipcheck] {checked} Clip(s) geprüft, {flagged} markiert "
          f"(Tonhöhe {'an' if use_pitch else 'aus'}, Einbettung {'an' if use_embed else 'aus'})", flush=True)
    return {"checked": checked, "flagged": flagged, "no_voice": no_voice, "todo": len(todo), "trimmable": trimmable}
