"""
Perfect Dataset GUI — Dataset-Prep-Tool für XTTS/RVC-Trainingsdaten.

Pipeline:
  1. Import & Vorverarbeitung        (fertig)
  2. Music/Noise Removal (Demucs htdemucs_ft + optional DeepFilterNet) (fertig)
  3. VAD-Segmentierung + Transkription (fertig)
  4. Review & Korrektur              (fertig)
  5. Export (XTTS + RVC)             (fertig)

GUI zweisprachig (Deutsch/Englisch, siehe i18n.py) — Deutsch ist Default.
"""
import json
import re
import subprocess
import sys
import pandas as pd
import numpy as np
import soundfile as sf
import gradio as gr

from pathlib import Path

from modules.audio_io import import_audio_files, list_raw_files
from modules.reset import reset_all, prune_old_runs
from modules import runs as runs_mod
from modules import exit_cleanup
from modules.separation_common import set_stage_callback
from modules.snapshot import create_snapshot, list_snapshots, restore_snapshot, delete_snapshot
from modules.demucs_separation import process_files as demucs_process_files, list_processed_files
from modules.uvr_separation import process_files as uvr_process_files
from modules.segment_and_transcribe import load_manifest, save_manifest, apply_edge_fade
from modules.quality_score import score_all as nisqa_score_all
from modules import settings
from modules import speaker_select
from export.export_package import export_package
from config import (
    WORKING_SAMPLE_RATE, EXPORT_SAMPLE_RATES, EXPORT_DIR, DATA_DIR, SEGMENTS_DIR, PROJECT_VERSION,
    SUPPORTED_TRANSCRIPTION_LANGUAGES, WHISPERX_LANGUAGE, PROCESSED_DIR, CURRENT_RUN_DIR,
)
from i18n import t
from modules import pdg_log

pdg_log.install()  # Konsolenausgabe zusätzlich in logs/pdg_JJJJ-MM-TT_HHMMSS.log

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".wma", ".opus"}
DEFAULT_LANG = "de"


def _lang_choices():
    return [("Deutsch", "de"), ("English", "en")]


def _input_lang_choices(lang):
    idx = 1 if lang == "de" else 2  # Index in SUPPORTED_TRANSCRIPTION_LANGUAGES-Tupel
    return [(row[idx], row[0]) for row in SUPPORTED_TRANSCRIPTION_LANGUAGES]


def Path_basename(p: str) -> str:
    return Path(p).name if p else "?"


def _raw_file_table():
    files = list_raw_files()
    return [[i + 1, f.name, False] for i, f in enumerate(files)]


def handle_raw_refresh():
    return _raw_file_table()


def handle_raw_save(table_data):
    files = list_raw_files()
    deleted = 0
    for row, f in zip(table_data, files):
        if bool(row[2]) and f.exists():
            f.unlink()
            deleted += 1
    msg = f"{deleted} gelöscht."
    return msg, _raw_file_table()


def _import_lines(results) -> str:
    lines = []
    for r in results:
        if r.target_path:
            extra = f" — {r.message}" if r.message else ""
            lines.append(
                f"✓ {Path_basename(r.source_path)} → {Path_basename(r.target_path)} "
                f"({r.original_sr} Hz → {r.target_sr} Hz, {r.duration_s:.1f}s){extra}"
            )
        else:
            lines.append(f"✗ {Path_basename(r.source_path)}: {r.message}")
    return "\n".join(lines)


def handle_import(files, folder_files, progress=gr.Progress()):
    combined = list(files or []) + list(folder_files or [])
    paths = [f.name for f in combined if Path(f.name).suffix.lower() in AUDIO_EXTENSIONS]
    if not paths:
        return "-", _raw_file_table()

    def _cb(i, n, name):
        progress(i / max(1, n), desc=f"Import ({min(i + 1, n)}/{n}) {name}")
    results = import_audio_files(paths, progress_cb=_cb)
    return _import_lines(results), _raw_file_table()


def handle_import_path(path_text, progress=gr.Progress()):
    """0.35.2: Import per Ordnerpfad — ohne Browser-Upload (keine Kopie nach /tmp/gradio), mit Fortschritt je Datei.
    Bereits importierte Dateien (gleicher Name) werden übersprungen, ein abgebrochener Import lässt sich so fortsetzen."""
    from modules.audio_io import list_audio_in_path
    files = list_audio_in_path(path_text)
    if not files:
        return f"⚠ Keine Audiodateien unter „{(path_text or '').strip()}“ gefunden (Pfad prüfen).", _raw_file_table()
    stems = [f.stem for f in files]
    dup = sorted({x for x in stems if stems.count(x) > 1})
    head = f"{len(files)} Datei(en) gefunden." + (f"\n⚠ Gleiche Dateinamen in Unterordnern (überschreiben sich): {', '.join(dup[:5])}" if dup else "")

    def _cb(i, n, name):
        progress(i / max(1, n), desc=f"Import ({min(i + 1, n)}/{n}) {name}")
    results = import_audio_files([str(f) for f in files], progress_cb=_cb, skip_existing=True)
    return head + "\n" + _import_lines(results), _raw_file_table()


def _sanitize_filename_part(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"[^\w\-]+", "_", s, flags=re.UNICODE)
    return s.strip("_")


def _dataset_summary_data():
    entries = load_manifest()
    count = len(entries)
    if count == 0:
        return None
    durations = [e.duration_s for e in entries]
    total_s = sum(durations)
    scored = [e.nisqa_mos for e in entries if e.nisqa_mos is not None]
    avg_nisqa = sum(scored) / len(scored) if scored else None

    bins = [(0, 3), (3, 5), (5, 7), (7, 10), (10, float("inf"))]
    bin_labels = ["<3s", "3-5s", "5-7s", "7-10s", "≥10s"]
    bin_counts = [0] * len(bins)
    for d in durations:
        for i, (lo, hi) in enumerate(bins):
            if lo <= d < hi:
                bin_counts[i] += 1
                break

    return {
        "count": count, "total_s": total_s, "avg_s": total_s / count,
        "min_s": min(durations), "max_s": max(durations),
        "avg_nisqa": avg_nisqa, "scored_count": len(scored),
        "bin_labels": bin_labels, "bin_counts": bin_counts,
    }


def handle_dataset_summary_refresh(lang):
    data = _dataset_summary_data()
    empty_df = pd.DataFrame({"bucket": [], "count": []})
    if data is None:
        return t(lang, "dataset_summary_empty"), empty_df

    h = int(data["total_s"] // 3600)
    m = int((data["total_s"] % 3600) // 60)
    s = int(data["total_s"] % 60)
    nisqa_text = (
        f"{data['avg_nisqa']:.2f} ({data['scored_count']}/{data['count']} bewertet)"
        if data["avg_nisqa"] is not None else t(lang, "dataset_summary_nisqa_none")
    )
    text = t(
        lang, "dataset_summary_text",
        count=data["count"], hms=f"{h}:{m:02d}:{s:02d}",
        avg=f"{data['avg_s']:.1f}", min=f"{data['min_s']:.1f}", max=f"{data['max_s']:.1f}",
        nisqa=nisqa_text,
    )
    df = pd.DataFrame({"bucket": data["bin_labels"], "count": data["bin_counts"]})
    return text, df


def handle_export_run(speaker_name=""):
    """Export in einen neuen, dauerhaften Ordner output/<Sprecher>_<Datum>_<Zeit>/ (0.29.0)."""
    res = export_package(speaker_name)
    if res["folder"] is None:
        return "\n".join([
            "⚠ Nichts exportiert — keine Clips vorhanden.",
            "Dafür müssen erst Tab 3 (Segmentierung + Transkription) und optional Tab 4 (Review) "
            "durchlaufen sein; Export liest ausschließlich aus den dort erzeugten Clips, nicht "
            "direkt aus Tab 2.",
        ])
    folder = res["folder"]
    lines = [
        f"✓ Ordner: {folder}",
        f"✓ ungeschnitten/ (nur Zielstimme): {res['uncut']} Datei(en)",
        f"✓ RVC/ ({EXPORT_SAMPLE_RATES['rvc']} Hz): {res['rvc']} Clips",
        f"✓ XTTS/ (LJSpeech, {EXPORT_SAMPLE_RATES['xtts']} Hz): {res['xtts']} Clips + metadata.csv",
        "Der Ordner wird von der Anwendung nie automatisch gelöscht.",
    ]
    if res["skipped_no_text"]:
        lines.append(f"⚠ {res['skipped_no_text']} Clips ohne Text: nur RVC, nicht XTTS.")
    lines += [f"  · {n}" for n in res["notes"] if "nicht bestätigt" in n or "fehlt" in n]
    if res["errors"]:
        lines.append(f"✗ {len(res['errors'])} Fehler:")
        lines.extend(f"   - {err}" for err in res["errors"])
    return "\n".join(lines)


def _processed_table_rows():
    files = list_processed_files()
    return [[i + 1, f.name, False] for i, f in enumerate(files)]


def handle_demucs_run(steps, engine, music_mode, progress=gr.Progress(), prescreen=False):
    raw_files = list_raw_files()
    if not raw_files:
        return "-", _processed_table_rows()

    steps = steps or []
    if not steps:
        return "Kein Schritt ausgewählt — bitte mindestens einen Haken setzen.", _processed_table_rows()
    do_separate, do_denoise, do_breath = "separate" in steps, "denoise" in steps, "breath" in steps
    do_pausefill = "pausefill" in steps
    if music_mode == "cut_music_sections" and not do_separate:
        do_separate = True
        print("[tab2] Hinweis: „Musik herausschneiden“ braucht die Trenn-Engine als Messgerät — Trennung wird für die Messung ausgeführt.", flush=True)
    print(f"[tab2] Schritte: Trennung={'ja' if do_separate else 'nein'} ({engine}), "
          f"Denoise={'ja' if do_denoise else 'nein'}, Pausen säubern={'ja' if do_pausefill else 'nein'}, "
          f"Atem={'ja' if do_breath else 'nein'}, Musik={'herausschneiden' if music_mode == 'cut_music_sections' else 'herausrechnen'}", flush=True)
    progress(0, desc="...")

    state = {"i": 1, "total": len(raw_files)}

    def _cb(i, total, filename):
        state["i"] = min(i + 1, total)
        progress(i / total, desc=f"({i}/{total}) {filename}")

    def _stage(name, msg):
        # Teilschritt-Meldung (Trennung/Denoise/Atem) im Fortschrittsbalken
        progress((state["i"] - 1) / state["total"], desc=f"({state['i']}/{state['total']}) {name}: {msg}")

    process_fn = uvr_process_files if engine == "uvr" else demucs_process_files
    extra, pre_lines = {}, []
    if prescreen and do_separate and engine == "uvr" and int(settings.get("PRESCREEN_ENABLED")) == 1:
        # 0.35.1: Musik-Schnelltest — UVR nur für Dateien mit Musik
        from modules import music_prescreen

        def _pcb(i, total, fn):
            progress(0.0, desc=f"Musik-Schnelltest ({i}/{total}) {fn}")
        progress(0, desc="Musik-Schnelltest ...")
        decisions, pre_lines = music_prescreen.screen_files(raw_files, progress_cb=_pcb)
        extra["separate_per_file"] = {k: (v == "separate") for k, v in decisions.items()}
    set_stage_callback(_stage)
    try:
        results = process_fn(
            raw_files, denoise=do_denoise, music_mode=music_mode, progress_cb=_cb,
            separate=do_separate, breath=do_breath, pausefill=do_pausefill, **extra,
        )
    finally:
        set_stage_callback(None)
    lines = list(pre_lines)
    for r in results:
        if r.success:
            suffix = f" ({r.info})" if r.info else ""
            lines.append(f"✓ {Path_basename(r.source_path)} → {Path_basename(r.target_path)}{suffix}")
        else:
            lines.append(f"✗ {Path_basename(r.source_path)}: {r.message}")
    if music_mode == "cut_music_sections":
        lines.append("ℹ „Herausschneiden“: Clips mit Musik werden erst beim Schneiden in Tab 3 verworfen. "
                     "Sind schon Clips aus einem früheren Lauf da, in Tab 3 neu schneiden "
                     "oder in Tab 4 „Clips mit ♪ löschen“ klicken.")
    return "\n".join(lines), _processed_table_rows()


def handle_processed_refresh():
    return _processed_table_rows()


def handle_processed_save(table_data):
    files = list_processed_files()
    deleted = 0
    for row, f in zip(table_data, files):
        if bool(row[2]) and f.exists():
            f.unlink()
            deleted += 1
    msg = f"{deleted} gelöscht."
    return msg, _processed_table_rows()



# ---------------------------------------------------------------------
# Tab 2b: Sprecher wählen (seit 0.27.0)
# ---------------------------------------------------------------------
SPEAKER_SLOTS = speaker_select.MAX_CLUSTERS


def _speaker_file_choices():
    return [f.name for f in list_processed_files()]


def _speaker_view(res, status):
    """Flache Liste von Updates: [status] + je Slot [Gruppe, Titel, 3x Audio, Haken] + [Tabelle]."""
    lang = DEFAULT_LANG
    out = [status]
    clusters = (res or {}).get("clusters", [])
    target = set((res or {}).get("target", []))
    for k in range(SPEAKER_SLOTS):
        if k < len(clusters):
            c = clusters[k]
            sim = c.get("sim_to_target")
            title = t(lang, "speaker_group_title", n=k + 1, dur=f"{c['duration_s']:.0f}",
                      sim=(t(lang, "speaker_sim", sim=f"{sim:.2f}") if sim is not None else ""))
            ex = list(c.get("examples", []))[:3]
            auds = [gr.update(value=str(Path(ex[i]).resolve()) if i < len(ex) and Path(ex[i]).exists() else None,
                              visible=i < len(ex)) for i in range(3)]
            out += [gr.update(visible=True), gr.update(value=title), *auds, gr.update(value=(k in target))]
        else:
            out += [gr.update(visible=False), gr.update(value=""),
                    gr.update(value=None, visible=False), gr.update(value=None, visible=False),
                    gr.update(value=None, visible=False), gr.update(value=False)]
    rows = [[round(s_, 2), round(e_, 2)] for s_, e_ in (res or {}).get("foreign", [])]
    out.append(gr.update(value=rows))
    return out


def handle_speaker_refresh():
    names = _speaker_file_choices()
    return gr.update(choices=names, value=(names[0] if names else None))


def handle_speaker_show(filename):
    """Vorhandene Analyse einer Datei anzeigen (ohne neu zu rechnen)."""
    if not filename:
        return _speaker_view(None, t(DEFAULT_LANG, "speaker_no_files"))
    res = speaker_select.load_analysis(Path(filename).stem)
    if res is None:
        return _speaker_view(None, t(DEFAULT_LANG, "speaker_no_analysis"))
    return _speaker_view(res, speaker_select.summarize(res) + ("" if res.get("confirmed") else "  (noch nicht übernommen)"))


def handle_speaker_analyze(filename, progress=gr.Progress()):
    if not filename:
        return _speaker_view(None, t(DEFAULT_LANG, "speaker_no_files"))
    path = Path(PROCESSED_DIR) / filename
    if not path.exists():
        return _speaker_view(None, t(DEFAULT_LANG, "speaker_no_files"))
    progress(0, desc="...")
    try:
        res = speaker_select.analyze_file(
            path, progress_cb=lambda i, n: progress(i / max(n, 1), desc=f"{filename}: {i}/{n}"))
    except Exception as e:
        import traceback
        traceback.print_exc()
        return _speaker_view(None, t(DEFAULT_LANG, "speaker_error", err=e))
    finally:
        speaker_select.release_model()
    status = speaker_select.summarize(res)
    if len(res.get("clusters", [])) <= 1:
        status += "\n" + t(DEFAULT_LANG, "speaker_single")
    else:
        status += "\n" + t(DEFAULT_LANG, "speaker_next_hint")
    return _speaker_view(res, status)


def handle_speaker_apply(filename, *checks):
    if not filename:
        return _speaker_view(None, t(DEFAULT_LANG, "speaker_no_files"))
    res = speaker_select.load_analysis(Path(filename).stem)
    if res is None:
        return _speaker_view(None, t(DEFAULT_LANG, "speaker_no_analysis"))
    target = [k for k, v in enumerate(checks) if v and k < len(res.get("clusters", []))]
    if res.get("clusters") and not target:
        return _speaker_view(res, t(DEFAULT_LANG, "speaker_pick_none"))
    res = speaker_select.apply_selection(Path(filename).stem, target)
    print(f"[speaker] {filename}: Zielstimme = {[k + 1 for k in target]}, "
          f"{len(res['foreign'])} fremde Abschnitt(e): "
          + ", ".join(f"{a:.1f}-{b:.1f}" for a, b in res["foreign"][:40]), flush=True)
    return _speaker_view(res, t(DEFAULT_LANG, "speaker_applied", summary=speaker_select.summarize(res)))


def handle_speaker_auto(filename, progress=gr.Progress()):
    """Alle Dateien ohne MANUELL bestätigte Auswahl nach der gemerkten Zielstimme
    bereinigen (0.30.0): alle anderen Stimmen gelten als fremd."""
    cur = Path(filename).stem if filename else None

    def view(status):
        res = speaker_select.load_analysis(cur) if cur else None
        return _speaker_view(res, status)

    if speaker_select.load_target_centroid() is None:
        return view(t(DEFAULT_LANG, "speaker_auto_no_target"))
    files = list_processed_files()
    lines, done, kept = [], 0, 0
    progress(0, desc="...")
    try:
        for i, f in enumerate(files):
            progress(i / max(len(files), 1), desc=f"{f.name} ({i + 1}/{len(files)})")
            prev = speaker_select.load_analysis(f.stem)
            if prev and prev.get("confirmed") and not prev.get("auto"):
                kept += 1
                continue
            try:
                res = speaker_select.auto_select_file(f)
            except Exception as e:
                import traceback
                traceback.print_exc()
                lines.append(t(DEFAULT_LANG, "speaker_auto_error", file=f.name, err=e))
                continue
            done += 1
            fo = res.get("foreign", [])
            if res.get("clusters") and not res.get("target"):
                best = max((c["sim_to_target"] for c in res["clusters"] if c.get("sim_to_target") is not None), default=None)
                lines.append(t(DEFAULT_LANG, "speaker_auto_none", file=f.name,
                               best="-" if best is None else f"{best:.2f}"))
            else:
                lines.append(t(DEFAULT_LANG, "speaker_auto_line", file=f.name,
                               target=[k + 1 for k in res.get("target", [])] or "-", n=len(fo),
                               sec=f"{sum(e - s for s, e in fo):.0f}"))
    finally:
        speaker_select.release_model()
    lines.append(t(DEFAULT_LANG, "speaker_auto_done", n=done, kept=kept))
    return view("\n".join(lines))


SEGMENT_WORKER_PATH = Path(__file__).resolve().parent / "modules" / "segment_and_transcribe.py"


def handle_segment_and_transcribe(device, input_language, progress=gr.Progress()):
    progress(0, desc="...")

    # whisperX läuft als EIGENER Prozess (nicht mehr in-process) — Grund:
    # whisperX nutzt intern CTranslate2 (faster-whisper), dessen GPU-Speicher
    # sich mit torch.cuda.empty_cache() nicht zuverlässig freigeben lässt.
    # Ein eigener Prozess garantiert beim Beenden die vollständige Freigabe
    # durch das Betriebssystem, unabhängig davon, was CTranslate2/pyannote
    # intern an Speicher gecacht halten (siehe CHANGELOG 0.20.7).
    try:   # 0.35.3: Sprache merken, der XTTS-Export schreibt sie als lang.txt
        (CURRENT_RUN_DIR / "language.txt").write_text(str(input_language).strip() + "\n", encoding="utf-8")
    except Exception:
        pass
    cmd = [sys.executable, str(SEGMENT_WORKER_PATH), "--device", device, "--language", input_language]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )

    entries_count = None
    skipped = []
    tail_lines = []
    try:
        for line in proc.stdout:
            line = line.rstrip("\n")
            if line.startswith("PDG_PROGRESS "):
                try:
                    _, i, total, filename = line.split(" ", 3)
                    progress(int(i) / int(total), desc=f"({i}/{total}) {filename}")
                except ValueError:
                    pass
            elif line.startswith("PDG_DONE "):
                rest = line[len("PDG_DONE "):]
                count_str, skipped_json = rest.split(" ", 1)
                entries_count = int(count_str)
                try:
                    skipped = json.loads(skipped_json)
                except Exception:
                    skipped = []
            else:
                print(line)  # [segment]-Meldungen & alles andere weiterhin im Terminal sichtbar
                tail_lines.append(line)
        proc.wait()
    except Exception:
        proc.kill()
        raise

    if proc.returncode != 0 or entries_count is None:
        tail = "\n".join(tail_lines[-15:])
        return (
            f"Fehler: Subprozess für Segmentierung/Transkription wurde mit Code "
            f"{proc.returncode} beendet, ohne ein Ergebnis zu melden.\n\n"
            f"Letzte Ausgabe:\n{tail}\n(voller Log im Terminal)"
        )

    entries = load_manifest()
    msg = f"{entries_count} clips."
    if skipped:
        msg += (
            f"\n\n⚠️ {len(skipped)} Datei(en) übersprungen (Fehler bei der Verarbeitung): "
            f"{', '.join(skipped)}. Das Manifest enthält trotzdem alle bis dahin bereits "
            "erfolgreich verarbeiteten Clips — nichts davon ist verloren. Details zum "
            "jeweiligen Fehler im Terminal-Log (Zeilen mit '[segment]')."
        )
    if not entries:
        msg += (
            "\n\nKeine Clips gefunden — keine Sprache erkannt, oder alle Abschnitte "
            "kürzer als die Mindest-Clip-Länge (Einstellungen-Tab). Details im Terminal-Log "
            "(Zeilen mit '[segment]')."
        )
    else:
        # NISQA direkt im Anschluss für alle Clips mitlaufen lassen, statt eines
        # separaten manuellen Klicks in Tab 4 — jetzt sogar mit noch mehr freiem
        # VRAM, weil der whisperX-Subprozess zu diesem Zeitpunkt schon komplett
        # beendet ist und seinen Speicher vollständig zurückgegeben hat.
        def _nisqa_cb(i, total, clip_id):
            progress(i / total, desc=f"NISQA-Bewertung ({i}/{total}) {clip_id}")

        scored, failed = nisqa_score_all(progress_cb=_nisqa_cb)
        msg += f"\n\n🎯 NISQA automatisch bewertet: {scored} Clip(s)."
        if failed:
            msg += f" {failed} fehlgeschlagen (NISQA-Server erreichbar? siehe START.sh)."
        cc = _run_clipcheck(progress, only_pending=True)
        if cc:
            msg += "\n\n👤 " + cc

    return msg


def _score_badge(value, threshold, higher_is_better=True):
    if value is None:
        return '<span style="color:#888;">n/a</span>'
    bad = (value < threshold) if higher_is_better else (value > threshold)
    color = "#d33" if bad else "#2a7"
    return f'<span style="color:{color};font-weight:bold;">{value:.2f}</span>'


REVIEW_PLAY_COL = 3  # Spaltenindex von "▶" in der Review-Tabelle (0-basiert)


_REVIEW_FILTER = "all"   # all | bad | suspicious (seit 0.29.0), nur die Anzeige betreffend


def _entry_is_bad(e) -> bool:
    """Rot = NISQA oder Round-Trip unter der jeweiligen Warnschwelle."""
    nt = settings.get("NISQA_MOS_RED_THRESHOLD")
    at = settings.get("ASR_CONFIDENCE_RED_THRESHOLD")
    return ((e.nisqa_mos is not None and e.nisqa_mos < nt)
            or (e.asr_confidence is not None and e.asr_confidence < at))


def _entry_is_visible(e, mode=None) -> bool:
    mode = mode or _REVIEW_FILTER
    if mode == "bad":
        return _entry_is_bad(e)
    if mode == "foreign":     # Clips mit Fremdstimme (👤, seit 0.33.0)
        from modules import clip_speaker
        return clip_speaker.is_foreign(clip_speaker.flag_for(e))
    if mode == "music":       # Clips, die im Original Musik hatten (♪, seit 0.31.3)
        from modules import music_detect
        return music_detect.is_music(music_detect.clip_fraction(e.source_file, e.start_s, e.end_s))
    if mode == "suspicious":  # rot ODER noch gar nicht bewertet
        return _entry_is_bad(e) or (e.nisqa_mos is None and e.asr_confidence is None)
    return True


def _review_table_rows(entries):
    """Zeilen der Review-Tabelle. Die Spalte 'Nr.' ist IMMER die Position in der
    vollständigen Clip-Liste (auch bei aktivem Filter, 0.29.0) — alle Handler
    ordnen Tabellenzeilen über diese Nummer den Clips zu, nicht über die
    Zeilenposition."""
    nisqa_threshold = settings.get("NISQA_MOS_RED_THRESHOLD")
    asr_threshold = settings.get("ASR_CONFIDENCE_RED_THRESHOLD")
    return [
        [i + 1, e.source_file, e.text, "▶",
         _score_badge(e.nisqa_mos, nisqa_threshold),
         _score_badge(e.asr_confidence, asr_threshold),
         _music_label(e),
         _class_mark(e),
         False]
        for i, e in enumerate(entries) if _entry_is_visible(e)
    ]


def _class_mark(e) -> str:
    """Spalte "+/-" (0.33.3): "+" = käme beim One-Click-Export nach hochwertig, "-" = nach zu_pruefen
    (gleiche Regeln wie der Export: Round-Trip-Mindestwert, Fremdstimme, ♪ je nach Einstellung)."""
    try:
        from modules import oneclick
        if oneclick.classify(e)[0] == "hochwertig":
            return '<span style="color:#2a7;font-weight:bold;font-size:1.3em;">+</span>'
        return '<span style="color:#d33;font-weight:bold;font-size:1.3em;">-</span>'
    except Exception:
        return ""


def _music_label(e) -> str:
    """Spalte "♪ 👤": Musik-Anteil (0.31.3) und/oder Fremdstimme (0.33.0)."""
    from modules import music_detect, clip_speaker
    parts = []
    try:
        m = music_detect.clip_label(e)
        if m:
            parts.append(m)
    except Exception:
        pass
    try:
        f = clip_speaker.label(e)
        if f:
            parts.append(f)
    except Exception:
        pass
    return " ".join(parts)


def _row_entry_index(row, entries):
    """Index im entries-Array für eine Tabellenzeile (über die Nr.-Spalte) oder None."""
    try:
        idx = int(float(row[0])) - 1
    except (TypeError, ValueError, IndexError):
        return None
    return idx if 0 <= idx < len(entries) else None


def handle_review_filter(choice, entries):
    global _REVIEW_FILTER
    _REVIEW_FILTER = choice if choice in ("all", "bad", "suspicious", "music", "foreign") else "all"
    rows = _review_table_rows(entries)
    return rows, t(DEFAULT_LANG, "review_filter_status", shown=len(rows), total=len(entries))


def _review_filter_choices(lang):
    return [
        (t(lang, "review_filter_all"), "all"),
        (t(lang, "review_filter_bad"), "bad"),
        (t(lang, "review_filter_suspicious"), "suspicious"),
        (t(lang, "review_filter_music"), "music"),
        (t(lang, "review_filter_foreign"), "foreign"),
    ]


def handle_review_select(evt: gr.SelectData, entries, table_data):
    """Schritt 1 des Clip-Ladens (muss DIREKT am select()-Ereignis hängen —
    nur an eine direkt gebundene Funktion reicht Gradio die Klickposition
    SelectData weiter). Bei Klick auf die ▶-Spalte: Player leeren (setzt
    dessen Trimm-Zustand zurück) und den gewünschten Clip in einem State
    vormerken, den handle_review_load_pending (Schritt 2, per .then()
    nachgeschaltet, braucht KEINE Klickdaten) dann lädt.

    Bei Klick auf eine andere Spalte (z.B. Transkript zum Bearbeiten) bleibt
    der Player unverändert und nichts wird vorgemerkt.

    Hintergrund: In 0.22.1 hing die Ladefunktion selbst per .then() hinter
    einem Leer-Schritt und erhielt dadurch keine Klickposition mehr
    (SelectData=None) -> Absturz, Wiedergabe komplett kaputt. Diese
    Aufteilung vermeidet das: die Funktion MIT Klickdaten bleibt direkt
    gebunden, nur die Funktion OHNE Klickdaten hängt hinten dran."""
    row, col = evt.index
    if col != REVIEW_PLAY_COL or row < 0 or row >= len(table_data):
        return gr.update(), None
    idx = _row_entry_index(table_data[row], entries)  # über die Nr.-Spalte (Filter!)
    if idx is None:
        return gr.update(), None
    clip_filename = entries[idx].clip_filename
    if not (SEGMENTS_DIR / clip_filename).exists():
        return gr.update(), None
    return None, clip_filename  # Player leeren + Clip vormerken


def handle_review_load_pending(pending_clip_filename):
    """Schritt 2 (per .then() nachgeschaltet): lädt den in Schritt 1
    vorgemerkten Clip in den (inzwischen geleerten) Player. Liefert zusätzlich
    den Clip-Dateinamen für handle_trim_apply zurück — der Player selbst kennt
    nach dem Trimmen nur noch die neuen Audiodaten, nicht mehr, zu welcher
    Datei sie gehören. Nichts vorgemerkt (Klick auf andere Spalte) -> alles
    unverändert lassen."""
    if not pending_clip_filename:
        return gr.update(), gr.update()
    return str(SEGMENTS_DIR / pending_clip_filename), pending_clip_filename


def handle_show_asr_suggestion(clip_filename, entries):
    """Zeigt zum ausgewählten Clip den Text, den die Round-Trip-Neu-
    Transkription gehört hat (0.24.3). Per .then() hinter dem Clip-Laden:
    braucht keine Klickdaten, liest nur den State des gewählten Clips."""
    if not clip_filename:
        return ""
    for e in entries:
        if e.clip_filename == clip_filename:
            if e.asr_text is None:
                return t(DEFAULT_LANG, "asr_suggestion_none")
            return e.asr_text
    return ""


def handle_apply_asr_suggestion(clip_filename, entries, table_data):
    """Übernimmt den Round-Trip-Text des gewählten Clips in die Transkript-
    Zelle der Tabelle. Bewusst NUR in die Tabelle (wie eine manuelle
    Bearbeitung) — gespeichert wird erst mit 'Änderungen speichern', und
    andere, noch ungespeicherte Änderungen in der Tabelle bleiben erhalten."""
    idx = next((i for i, e in enumerate(entries) if e.clip_filename == clip_filename), None) if clip_filename else None
    if idx is None or not (entries[idx].asr_text or "").strip():
        return t(DEFAULT_LANG, "asr_apply_none"), table_data
    rows = [list(r) for r in table_data]
    pos = next((k for k, r in enumerate(rows) if _row_entry_index(r, entries) == idx), None)
    if pos is None:  # Clip durch den Filter gerade ausgeblendet
        return t(DEFAULT_LANG, "asr_apply_none"), table_data
    rows[pos][2] = entries[idx].asr_text.strip()
    return t(DEFAULT_LANG, "asr_apply_done", nr=idx + 1), rows


def handle_trim_apply(audio_value, clip_filename, entries):
    """Speichert das im Player getrimmte Audio als neue Version der Clip-
    Datei. audio_value kommt vom gr.Audio mit type='numpy': (samplerate,
    numpy_array) nach Bestätigen des Trims in der Wellenform-Ansicht — als
    16-bit-Integer-Werte (-32768..32767), NICHT normalisiertes Float (siehe
    Gradio-Doku zu Audio.preprocess). Vor jeder Rechnung deshalb erst nach
    float32 im Bereich [-1, 1] umrechnen, wie der Rest des Projekts es auch
    handhabt (z.B. _trim_and_fade in segment_and_transcribe.py).

    Zusätzlich ein kurzer Fade-in/-out: Gradios Trim schneidet hart, ohne
    jede Überblendung — das erzeugt an einem ungünstigen Schnittpunkt
    (fernab eines Nulldurchgangs) ein hörbares Klick-/Clipping-Geräusch."""
    if not clip_filename or audio_value is None:
        return t(DEFAULT_LANG, "trim_status_none"), entries, _review_table_rows(entries)

    sr, audio_np = audio_value
    audio_np = np.asarray(audio_np)
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1)  # mehrkanalig -> auf Mono reduzieren
    # Robust gegen beide Varianten: Ganzzahl-Array (int16, Gradio-Doku) ODER
    # bereits float. Float-Werte außerhalb [-1, 1] (= int16-Skala als float)
    # werden ebenfalls durch 32768 geteilt; danach hart auf [-1, 1] begrenzt,
    # damit das Schreiben als PCM_16 nie übersteuert (hörbares Clipping).
    if np.issubdtype(audio_np.dtype, np.integer):
        audio_f32 = audio_np.astype(np.float32) / float(np.iinfo(audio_np.dtype).max + 1)
    else:
        audio_f32 = audio_np.astype(np.float32)
        if audio_f32.size and float(np.max(np.abs(audio_f32))) > 1.5:
            audio_f32 = audio_f32 / 32768.0
    audio_f32 = np.clip(audio_f32, -1.0, 1.0)

    audio_f32 = apply_edge_fade(audio_f32, sr, settings.get("FADE_DURATION_S")) if sr else audio_f32

    clip_path = SEGMENTS_DIR / clip_filename
    sf.write(str(clip_path), audio_f32, sr, subtype="PCM_16")

    new_duration = len(audio_f32) / sr if sr else 0.0
    for e in entries:
        if e.clip_filename == clip_filename:
            e.duration_s = new_duration
            break
    save_manifest(entries)

    status = t(DEFAULT_LANG, "trim_status_saved", filename=clip_filename, duration=f"{new_duration:.2f}")
    return status, entries, _review_table_rows(entries)


def handle_review_refresh():
    entries = load_manifest()
    return entries, _review_table_rows(entries)


def handle_nisqa_score_all(progress=gr.Progress()):
    progress(0, desc="...")

    def _cb(i, total, clip_id):
        progress(i / total, desc=f"({i}/{total}) {clip_id}")

    scored, failed = nisqa_score_all(progress_cb=_cb)
    entries = load_manifest()
    msg = f"{scored} bewertet"
    if failed:
        msg += f", {failed} fehlgeschlagen (NISQA-Server erreichbar? siehe START.sh)"
    return entries, _review_table_rows(entries), msg


ROUNDTRIP_WORKER_PATH = Path(__file__).resolve().parent / "modules" / "roundtrip_check.py"


def handle_roundtrip_check(progress=gr.Progress()):
    """Seit 0.31.3: nur rote, ungeprüfte und seit der letzten Bewertung geänderte Clips."""
    return _run_roundtrip(True, progress)


def handle_roundtrip_check_all(progress=gr.Progress()):
    """Alle Clips neu bewerten (auch grüne, unveränderte)."""
    return _run_roundtrip(False, progress)


def _run_roundtrip(pending: bool, progress):
    """Round-Trip-Check als eigenständiger Subprozess (gleiches Prinzip wie
    handle_segment_and_transcribe seit 0.20.7) — garantiert vollständige
    GPU-Speicherfreigabe beim Beenden."""
    progress(0, desc="...")

    cmd = [sys.executable, str(ROUNDTRIP_WORKER_PATH)] + (["--pending"] if pending else [])
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    scored, failed = None, None
    tail_lines = []
    try:
        for line in proc.stdout:
            line = line.rstrip("\n")
            if line.startswith("PDG_PROGRESS "):
                try:
                    _, i, total, clip_id = line.split(" ", 3)
                    progress(int(i) / int(total), desc=f"({i}/{total}) {clip_id}")
                except ValueError:
                    pass
            elif line.startswith("PDG_DONE "):
                try:
                    _, scored_str, failed_str = line.split(" ", 2)
                    scored, failed = int(scored_str), int(failed_str)
                except ValueError:
                    pass
            else:
                print(line)
                tail_lines.append(line)
        proc.wait()
    except Exception:
        proc.kill()
        raise

    entries = load_manifest()
    if proc.returncode != 0 or scored is None:
        tail = "\n".join(tail_lines[-15:])
        msg = f"Fehler: Round-Trip-Subprozess mit Code {proc.returncode} beendet.\n\nLetzte Ausgabe:\n{tail}"
        return entries, _review_table_rows(entries), msg

    msg = f"{scored} geprüft"
    if failed:
        msg += f", {failed} fehlgeschlagen"
    return entries, _review_table_rows(entries), msg


def handle_roundtrip_check_tab3(progress=gr.Progress()):
    """Round-Trip-Check ausgelöst aus Tab 3: gleicher Ablauf wie in Tab 4, das
    Ergebnis erscheint aber zusätzlich direkt in der Review-Tabelle von Tab 4
    (kein 'Neu laden' mehr nötig); die Statuszeile geht ins Tab-3-Log."""
    entries, rows, msg = handle_roundtrip_check(progress)
    return msg, entries, rows


RECLIP_WORKER_PATH = Path(__file__).resolve().parent / "modules" / "reclip.py"


def _run_clipcheck(progress=None, only_pending: bool = True) -> str:
    """Sprecher-Feinprüfung der Clips (seit 0.33.0, modules/clip_speaker.py). Gibt eine Statuszeile zurück
    (leer, wenn aus oder keine Zielstimme vorhanden). Fehler brechen den Ablauf nicht ab."""
    if int(settings.get("CLIPCHECK_ENABLED")) != 1:
        return ""
    from modules import clip_speaker
    entries = load_manifest()
    if not entries:
        return ""
    def _cb(i, total):
        if progress is not None:
            try:
                progress(i / max(total, 1), desc=f"Sprecher-Prüfung ({i}/{total})")
            except Exception:
                pass
    try:
        r = clip_speaker.check_all(entries, only_pending=only_pending, progress_cb=_cb)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"Sprecher-Prüfung fehlgeschlagen: {type(e).__name__}: {e}"
    if not r["checked"]:
        if r["no_voice"]:
            return "Sprecher-Prüfung: keine Zielstimme vorhanden (Referenz in Tab 1 oder Auswahl in Tab 2b) — übersprungen."
        return ""
    return (f"Sprecher-Prüfung: {r['checked']} Clip(s) geprüft, {r['flagged']} mit Fremdstimme (👤)"
            + (f", davon {r.get('trimmable', 0)} beim Neu-Zuschnitt herausschneidbar" if r["flagged"] else ""))


def handle_clipcheck(progress=gr.Progress()):
    """Tab 4: Sprecher-Prüfung der Clips (nur neue/geänderte; Clips mit schon vorhandenem Ergebnis bleiben)."""
    entries = load_manifest()
    if not entries:
        return entries, _review_table_rows(entries), "Keine Clips vorhanden."
    if int(settings.get("CLIPCHECK_ENABLED")) != 1:
        return entries, _review_table_rows(entries), "Sprecher-Prüfung ist aus (Einstellung CLIPCHECK_ENABLED = 0)."
    msg = _run_clipcheck(progress, only_pending=False)     # Knopf = alle Clips neu prüfen (z. B. nach geänderten Einstellungen)
    entries = load_manifest()
    return entries, _review_table_rows(entries), msg or "Sprecher-Prüfung: nichts geprüft (keine Zielstimme vorhanden?)."


def handle_reclip(progress=gr.Progress()):
    """Kontrollschleife (Pete-Idee) als eigenständiger Subprozess: schneidet
    Clips unterhalb der Round-Trip-Warnschwelle automatisch neu, mit
    Sicherheitsnetz (Rückfall auf Original bei keiner Verbesserung)."""
    progress(0, desc="...")

    cmd = [sys.executable, str(RECLIP_WORKER_PATH)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    improved, still_bad, skipped = None, None, None
    foreign_cut = 0
    tail_lines = []
    try:
        for line in proc.stdout:
            line = line.rstrip("\n")
            if line.startswith("PDG_PROGRESS "):
                try:
                    _, i, total, clip_id = line.split(" ", 3)
                    progress(int(i) / int(total), desc=f"({i}/{total}) {clip_id}")
                except ValueError:
                    pass
            elif line.startswith("PDG_FOREIGN "):
                try:
                    foreign_cut = int(line.split(" ", 1)[1])
                except ValueError:
                    pass
            elif line.startswith("PDG_DONE "):
                try:
                    _, improved_str, still_bad_str, skipped_str = line.split(" ", 3)
                    improved, still_bad, skipped = int(improved_str), int(still_bad_str), int(skipped_str)
                except ValueError:
                    pass
            else:
                print(line)
                tail_lines.append(line)
        proc.wait()
    except Exception:
        proc.kill()
        raise

    entries = load_manifest()
    if proc.returncode != 0 or improved is None:
        tail = "\n".join(tail_lines[-15:])
        msg = f"Fehler: Neu-Zuschnitt-Subprozess mit Code {proc.returncode} beendet.\n\nLetzte Ausgabe:\n{tail}"
        return entries, _review_table_rows(entries), msg

    msg = f"{improved} Clip(s) verbessert, {still_bad} weiterhin unterhalb der Schwelle"
    if skipped:
        msg += f", {skipped} übersprungen (Datei fehlt)"
    if foreign_cut:
        msg += f"; bei {foreign_cut} Clip(s) Fremdstimme am Rand herausgeschnitten"
    cc = _run_clipcheck(progress, only_pending=True)      # geänderte Clips neu prüfen
    if cc:
        msg += "\n" + cc
    entries = load_manifest()
    return entries, _review_table_rows(entries), msg


def handle_delete_music_clips():
    """Löscht alle Clips mit ♪ (Musik im Original, 0.31.4) — wirkt in beiden Modi und
    auch auf bereits geschnittene Clips (Tab 3 muss dafür nicht neu laufen)."""
    from modules import music_detect
    entries = load_manifest()
    kept, deleted = [], 0
    for e in entries:
        if music_detect.is_music(music_detect.clip_fraction(e.source_file, e.start_s, e.end_s)):
            (SEGMENTS_DIR / e.clip_filename).unlink(missing_ok=True)
            deleted += 1
        else:
            kept.append(e)
    if deleted:
        save_manifest(kept)
    print(f"[music] Tab 4: {deleted} Clip(s) mit ♪ gelöscht, {len(kept)} übrig", flush=True)
    return kept, _review_table_rows(kept), f"{deleted} Clip(s) mit ♪ gelöscht, {len(kept)} übrig."


# ---------------------------------------------------------------------
# One-Click-Dataset (seit 0.32.0)
# ---------------------------------------------------------------------
def _ref_paths(ref) -> list:
    """Pfade der Referenz-Eingabe (eine Datei, mehrere Dateien oder nichts)."""
    if not ref:
        return []
    items = ref if isinstance(ref, (list, tuple)) else [ref]
    out = []
    for it in items:
        p = getattr(it, "name", it)
        if p:
            out.append(str(p))
    return out


def handle_reference_set(ref_file):
    """Referenz-Clip(s) (nur Zielstimme) sofort in einen Stimm-Fingerabdruck umrechnen (seit 0.33.0 auch mehrere)."""
    from modules import oneclick
    paths = _ref_paths(ref_file)
    if not paths:
        return "Keine Referenz — der One-Click-Ablauf nimmt dann alle Stimmen der Aufnahmen (keine Sprecher-Auswahl)."
    try:
        info = oneclick.set_reference(paths)
    except Exception as e:
        return f"⚠ Referenz konnte nicht verwendet werden: {e}"
    msg = (f"✓ Zielstimme gemerkt ({info['files']} Datei(en), {info['duration_s']:.0f} s, {info['windows']} Fenster, "
           f"Einheitlichkeit {info['cohesion']:.2f}).")
    if info["warning"]:
        msg += "\n⚠ " + info["warning"]
    return msg


def _oneclick_tail(msg, entries=None):
    """Ausgabe-Tupel: Log + (optional) Tabellen aktualisieren."""
    if entries is None:
        return msg, gr.update(), gr.update(), gr.update(), gr.update()
    return msg, _raw_file_table(), _processed_table_rows(), entries, _review_table_rows(entries)


def handle_oneclick(files, folder_files, ref_file, speaker_name, device, input_language, progress=gr.Progress(), folder_path=""):
    """Alles in einem Rutsch: Import -> Referenz-Stimme -> Tab 2 (Standard) -> Sprecher-Auswahl nach
    Referenz -> Tab 3 -> Round-Trip -> automatischer Neu-Zuschnitt -> Export in zwei Ordner
    (hochwertig / zu_pruefen). Generator: das Log füllt sich Schritt für Schritt."""
    from modules import oneclick
    log = []

    def say(m):
        log.append(m)
        print(f"[oneclick] {m}", flush=True)
        return _oneclick_tail("\n".join(log))

    new_paths = [f.name for f in (list(files or []) + list(folder_files or []))
                 if Path(f.name).suffix.lower() in AUDIO_EXTENSIONS]
    if (folder_path or "").strip():   # 0.35.2: Ordnerpfad statt Browser-Upload
        from modules.audio_io import list_audio_in_path
        new_paths += [str(f) for f in list_audio_in_path(folder_path)]
    ref_path = _ref_paths(ref_file)
    _chg = settings.changed()
    yield say("Eigene Einstellungen (settings.json): " +
              (", ".join(f"{k}={v}" for k, v in sorted(_chg.items())) if _chg
               else "keine — es gelten die Werkseinstellungen. (Änderungen im Tab Einstellungen wirken erst nach „Speichern“.)"))

    # --- 0. Vorprüfung / frischer Lauf --------------------------------------------------
    have_raw = bool(list_raw_files())
    if not new_paths and not have_raw:
        yield say("⚠ Keine Audiodateien — bitte in Tab 1 Dateien oder einen Ordner hochladen.")
        return
    try:
        if oneclick.run_has_pipeline_data():
            stash = oneclick.stash_inputs()      # Roh-Dateien + Fingerabdruck der Zielstimme retten
            if new_paths:
                stash["raw"] = []                # neue Uploads ersetzen die alten Roh-Dateien
            yield say("Im aktiven Lauf liegen schon Ergebnisse — ein frischer Lauf wird angelegt (der bisherige bleibt erhalten, siehe Einstellungen).")
            yield say(reset_all().replace("\n", " | "))
            oneclick.restore_inputs(stash)
    except Exception as e:
        import traceback
        traceback.print_exc()
        yield say(f"✗ Vorbereitung fehlgeschlagen: {e}")
        return

    # --- 1. Import ------------------------------------------------------------------------
    progress(0.0, desc="Import")
    if new_paths:
        res = import_audio_files(new_paths)
        ok = [r for r in res if r.target_path]
        yield say(f"1/7 Import: {len(ok)} von {len(res)} Datei(en) importiert." +
                  "".join(f"\n   ✗ {Path_basename(r.source_path)}: {r.message}" for r in res if not r.target_path))
    raw_files = list_raw_files()
    if not raw_files:
        yield say("✗ Nach dem Import sind keine Dateien vorhanden — Abbruch.")
        return
    yield say(f"1/7 Import: {len(raw_files)} Datei(en) im Lauf.")

    # --- 2. Referenz-Stimme ------------------------------------------------------------------
    use_speaker = False
    if ref_path:
        msg = handle_reference_set(ref_file)
        yield say("2/7 Referenz-Stimme: " + msg)
        use_speaker = msg.startswith("✓")
    elif speaker_select.load_target_centroid() is not None:
        use_speaker = True
        yield say("2/7 Referenz-Stimme: gemerkte Zielstimme aus früherer Auswahl wird verwendet.")
    else:
        yield say("2/7 Referenz-Stimme: keine — alle Stimmen der Aufnahmen bleiben erhalten (Sprecher-Auswahl übersprungen).")

    # --- 3. Tab 2 (Standard) -----------------------------------------------------------------
    try:
        out, _ = handle_demucs_run(oneclick.DEFAULT_STEPS, oneclick.DEFAULT_ENGINE, oneclick.DEFAULT_MUSIC_MODE,
                                   progress=oneclick.StageProgress(progress, 0.02, 0.55, "3/7 Audio bereinigen"),
                                   prescreen=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        yield say(f"✗ Audio bereinigen fehlgeschlagen: {e}")
        return
    n_proc = len(list_processed_files())
    fails = [l for l in out.splitlines() if l.startswith("✗")]
    pre = [l for l in out.splitlines() if l.startswith("Musik-Schnelltest") or l.startswith("[prescreen]")]
    yield say(f"3/7 Audio bereinigen (UVR, Denoise, Pausen säubern, Atem): {n_proc} Datei(en) fertig." +
              ("".join("\n   " + l for l in pre) if pre else "") +
              ("".join("\n   " + l for l in fails) if fails else ""))
    if not n_proc:
        yield say("✗ Keine bereinigte Datei — Abbruch. (Läuft der UVR-Server? siehe START.sh)")
        return

    # --- 4. Sprecher-Auswahl nach Referenz -------------------------------------------------
    if use_speaker:
        try:
            files_p = list_processed_files()
            no_match = []
            for i, f in enumerate(files_p):
                progress(0.55 + 0.08 * i / max(len(files_p), 1), desc=f"4/7 Sprecher-Auswahl — {f.name} ({i + 1}/{len(files_p)})")
                try:
                    r = speaker_select.auto_select_file(f)
                    if r.get("clusters") and not r.get("target"):
                        no_match.append(f.name)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    no_match.append(f"{f.name} (Fehler: {e})")
        finally:
            speaker_select.release_model()
        yield say(f"4/7 Sprecher-Auswahl nach Referenz-Stimme: {len(files_p) - len(no_match)} von {len(files_p)} Datei(en) mit passender Stimme." +
                  ("".join(f"\n   ⚠ keine passende Stimme in {n} — liefert keine Clips (Schwelle SPEAKER_TARGET_MIN_SIM senken?)" for n in no_match) if no_match else ""))
    else:
        yield say("4/7 Sprecher-Auswahl: übersprungen.")

    # --- 5. Tab 3 -----------------------------------------------------------------------------
    try:
        seg_msg = handle_segment_and_transcribe(device, input_language,
                                                progress=oneclick.StageProgress(progress, 0.63, 0.85, "5/7 Segmentieren + Transkribieren"))
    except Exception as e:
        import traceback
        traceback.print_exc()
        yield say(f"✗ Segmentierung fehlgeschlagen: {e}")
        return
    entries = load_manifest()
    yield say(f"5/7 Segmentieren + Transkribieren + NISQA: {len(entries)} Clip(s).")
    if not entries:
        yield say("✗ Keine Clips — Abbruch.\n" + seg_msg)
        return

    # --- 6. Round-Trip + Neu-Zuschnitt ---------------------------------------------------------
    entries, _rows, rt_msg = _run_roundtrip(False, oneclick.StageProgress(progress, 0.85, 0.93, "6/7 Round-Trip-Prüfung"))
    yield say(f"6/7 Round-Trip-Prüfung: {rt_msg}.")
    if int(settings.get("ONECLICK_RECLIP")) == 1:
        entries, _rows, rc_msg = handle_reclip(oneclick.StageProgress(progress, 0.93, 0.97, "6/7 Mangelhafte Clips neu schneiden"))
        yield say(f"6/7 Automatischer Neu-Zuschnitt: {rc_msg}.")

    # --- 7. Export in zwei Ordner --------------------------------------------------------------
    progress(0.97, desc="7/7 Export")
    try:
        from export.export_package import export_split, export_perfect
        perfect = int(settings.get("ONECLICK_EXPORT_MODE")) == 0
        res = export_perfect(speaker_name) if perfect else export_split(speaker_name)
    except Exception as e:
        import traceback
        traceback.print_exc()
        yield say(f"✗ Export fehlgeschlagen: {e}")
        yield _oneclick_tail("\n".join(log), load_manifest())
        return
    yield say("7/7 Export" + (" (perfekter Datensatz):\n" + _export_perfect_text(res) if perfect
                              else " (alle Daten, zwei Ordner):\n" + _export_split_text(res)))
    progress(1.0, desc="fertig")
    yield _oneclick_tail("\n".join(log) + "\n\n✅ Fertig. Die Clips liegen jetzt auch in Tab 4 zur Nachkontrolle; "
                         "nach Korrekturen dort in Tab 5 den Export erneut ausführen.", load_manifest())


def _export_split_text(res) -> str:
    if res["folder"] is None:
        return "⚠ Nichts exportiert — keine Clips vorhanden."
    lines = [f"✓ Ordner: {res['folder']}",
             f"✓ hochwertig/: {res['good']} Clips ({res['good_s'] / 60:.1f} min) — XTTS + RVC",
             f"✓ zu_pruefen/: {res['review']} Clips ({res['review_s'] / 60:.1f} min) — XTTS + RVC + pruefliste.csv"]
    if res["review_reasons"]:
        lines.append("   Gründe: " + ", ".join(f"{k}: {v}" for k, v in sorted(res["review_reasons"].items())))
    lines.append(f"✓ ungeschnitten/: {res['uncut']} Datei(en)")
    if res["errors"]:
        lines.append(f"✗ {len(res['errors'])} Fehler:")
        lines.extend(f"   - {e}" for e in res["errors"][:10])
    return "\n".join(lines)


def _export_perfect_text(res) -> str:
    """Meldung zum perfekten Datensatz (auch im One-Click-Log): nennt die Mengenbegrenzung."""
    if res["folder"] is None:
        if res.get("available", 0) == 0 and res.get("review", 0):
            return (f"⚠ Nichts exportiert — von {res['review']} Clips ist keiner „hochwertig“ "
                    "(Schwelle ONECLICK_GOOD_MIN_SCORE senken oder in Tab 4 prüfen).")
        return "⚠ Nichts exportiert — keine Clips vorhanden."

    def lim(m, got_s, avail_s):
        if m <= 0:
            return "unbegrenzt"
        if got_s >= avail_s - 0.01:
            return f"Grenze {m:g} min nicht erreicht, alles übernommen"
        return f"auf {m:g} min begrenzt"
    lines = [f"✓ Ordner: {res['folder']}",
             f"✓ Verfügbar „hochwertig“: {res['available']} Clips ({res['available_s'] / 60:.1f} min); "
             f"nicht hochwertig, nicht exportiert: {res['review']}",
             f"✓ XTTS/: {res['xtts']} Clips ({res['xtts_s'] / 60:.1f} min) — {lim(res['xtts_limit_min'], res['xtts_s'], res['available_s'])} "
             f"(Einstellung PERFECT_XTTS_MIN)",
             f"✓ RVC/: {res['rvc']} Clips ({res['rvc_s'] / 60:.1f} min) — {lim(res['rvc_limit_min'], res['rvc_s'], res['xtts_s'])} "
             f"(Einstellung PERFECT_RVC_MIN)"]
    if res["errors"]:
        lines.append(f"✗ {len(res['errors'])} Fehler:")
        lines.extend(f"   - {e}" for e in res["errors"][:10])
    return "\n".join(lines)


def handle_export_perfect(speaker_name=""):
    """Tab 5: perfekter Datensatz (nur beste Clips, begrenzte Menge)."""
    from export.export_package import export_perfect
    text = _export_perfect_text(export_perfect(speaker_name))
    print(f"[export] Perfekter Datensatz:\n{text}", flush=True)
    return text


def _merge_choices():
    from export.merge_exports import list_exports
    return list_exports()


def handle_merge_refresh():
    return gr.update(choices=_merge_choices())


def handle_merge(selected, merged_name):
    """Tab 5 (0.35.2): gewählte Export-Ordner zu einem Datensatz zusammenführen."""
    from export.merge_exports import merge
    if not selected:
        return "⚠ Bitte mindestens einen Export-Ordner wählen."
    r = merge(list(selected), merged_name)
    if r["folder"] is None:
        return "⚠ Nichts zusammengeführt.\n" + "\n".join(r["notes"])
    lines = [f"✓ Ordner: {r['folder']}",
             f"✓ XTTS/: {r['xtts']} Clips ({r['xtts_s'] / 60:.1f} min) + metadata.csv, metadata_train.csv ({r['train']}) / metadata_eval.csv ({r['eval']}), lang.txt",
             f"✓ RVC/: {r['rvc']} Clips ({r['rvc_s'] / 60:.1f} min)"]
    if r["renamed"]:
        lines.append(f"ℹ {r['renamed']} Datei(en) wegen gleicher Namen umbenannt (Suffix -2, -3 …)")
    lines += [f"   · {x}" for x in r["sources"]] + [f"⚠ {n}" for n in r["notes"]]
    if r["errors"]:
        lines.append(f"✗ {len(r['errors'])} Fehler:")
        lines.extend(f"   - {e}" for e in r["errors"][:10])
    text = "\n".join(lines)
    print(f"[export] Zusammenführen:\n{text}", flush=True)
    return text


def handle_export_split(speaker_name=""):
    """Tab 5: Export in zwei Ordner (hochwertig / zu_pruefen) aus dem aktuellen Stand."""
    from export.export_package import export_split
    return _export_split_text(export_split(speaker_name))


def handle_review_save(table_data, entries):
    if not entries:
        return entries, _review_table_rows(entries), "-"

    # Gegen den AKTUELLEN Manifest-Stand mergen statt ihn blind zu überschreiben:
    # Falls zwischenzeitlich (z.B. durch einen erneuten Lauf von Tab 3, während
    # dieser Tab noch den alten Stand zeigt) neue Clips hinzugekommen sind,
    # dürfen die hier nicht verschwinden, nur weil sie nicht in der gerade
    # angezeigten Tabelle stehen.
    current_by_id = {e.id: e for e in load_manifest()}
    deleted = 0
    for row in table_data:
        ei = _row_entry_index(row, entries)  # über die Nr.-Spalte (Filter!)
        if ei is None:
            continue
        e = entries[ei]
        if e.id not in current_by_id:
            continue  # zwischenzeitlich anderweitig entfernt -> nichts zu tun
        delete_flag = bool(row[8])
        if delete_flag:
            clip_path = SEGMENTS_DIR / e.clip_filename
            if clip_path.exists():
                clip_path.unlink()
            del current_by_id[e.id]
            deleted += 1
            continue
        current_by_id[e.id].text = str(row[2])

    kept = list(current_by_id.values())
    save_manifest(kept)
    msg = f"{deleted} gelöscht, {len(kept)} übrig."
    return kept, _review_table_rows(kept), msg


def handle_reset(confirm):
    if not confirm:
        no_change = (
            "-", _raw_file_table(), _processed_table_rows(), gr.update(), gr.update(),
            gr.update(), gr.update(), gr.update(),
        )
        return no_change
    summary = reset_all()
    return (
        summary, _raw_file_table(), _processed_table_rows(),
        "",           # Tab 3: Log leeren
        [], [],       # Tab 4: review_entries + review_table leeren
        "",           # Tab 4: review_status leeren
        "",           # Tab 5: Export-Log leeren
    )


def handle_snapshot_create(label):
    name = create_snapshot(label)
    choices = list_snapshots()
    return name, gr.update(choices=choices, value=name)


def handle_snapshot_restore(name):
    if not name:
        return "-", _raw_file_table(), _processed_table_rows()
    msg = restore_snapshot(name)
    return msg, _raw_file_table(), _processed_table_rows()


def handle_snapshot_delete(name):
    if not name:
        return "-", gr.update(choices=list_snapshots(), value=None)
    msg = delete_snapshot(name)
    return msg, gr.update(choices=list_snapshots(), value=None)


# ---------------------------------------------------------------------
# UI aufbauen — jede übersetzbare Komponente wird in TR gesammelt, damit
# der Sprachwechsel-Handler am Ende alle auf einmal aktualisieren kann.
# ---------------------------------------------------------------------

# Nach einem Reset wird die Seite neu geladen: das leert ALLE Eingabefelder und
# Anzeigen (auch Player, Tab-4-Auswahl, Sprechername) und springt zu Tab 1.
_QUIT = {"force_delete": False}   # 0.34.0: vom Beenden-Knopf gesetzt (Löschen nach ausdrücklicher Bestätigung)


def _schedule_quit(force_delete: bool):
    """Beendet den Server kurz nach der Antwort an den Browser (läuft über den normalen SIGINT-Pfad → Aufräumen → exit)."""
    import os, signal, threading
    _QUIT["force_delete"] = bool(force_delete)

    def _go():
        import time
        time.sleep(1.5)
        os.kill(os.getpid(), signal.SIGINT)
    threading.Thread(target=_go, daemon=True).start()


_RELOAD_JS = "() => { setTimeout(() => { window.location.reload(); }, 400); }"
_RELOAD_IF_JS = "(confirmed) => { if (confirmed) { setTimeout(() => { window.location.reload(); }, 400); } }"

def _steps_choices(lang):
    return [(t(lang, "step_separate"), "separate"), (t(lang, "step_denoise"), "denoise"),
            (t(lang, "step_pausefill"), "pausefill"), (t(lang, "step_breath"), "breath")]


TR = []  # Liste von (component, kind) — kind bestimmt, welches gr.update()-Feld befüllt wird


def reg(component, kind, key):
    TR.append((component, kind, key))
    return component


def _nav_row(prev_id, next_id):
    """Zurück/Weiter ganz unten in jedem Tab (0.31.1): links Zurück, rechts Weiter."""
    with gr.Row():
        if prev_id:
            b = gr.Button(t(DEFAULT_LANG, "nav_back"), scale=0, min_width=160)
            reg(b, "value", "nav_back")
            b.click(fn=lambda: gr.update(selected=prev_id), inputs=[], outputs=[main_tabs]).then(
                fn=None, inputs=None, outputs=None, js="() => window.scrollTo({top: 0, behavior: 'smooth'})")
        else:
            gr.HTML("")
        if next_id:
            gr.HTML("")
            b = gr.Button(t(DEFAULT_LANG, "nav_next"), scale=0, min_width=160, variant="primary")
            reg(b, "value", "nav_next")
            b.click(fn=lambda: gr.update(selected=next_id), inputs=[], outputs=[main_tabs]).then(
                fn=None, inputs=None, outputs=None, js="() => window.scrollTo({top: 0, behavior: 'smooth'})")


with gr.Blocks(title="Perfect Dataset GUI") as demo:
    gr.Markdown(f"# 🎙️ Perfect Dataset GUI `v{PROJECT_VERSION}`")
    subtitle_md = gr.Markdown(t(DEFAULT_LANG, "app_subtitle"))
    workstandard_md = gr.Markdown(t(
        DEFAULT_LANG, "workstandard_line",
        sr=WORKING_SAMPLE_RATE, xtts=EXPORT_SAMPLE_RATES["xtts"], rvc=EXPORT_SAMPLE_RATES["rvc"],
    ))
    reg(subtitle_md, "value", "app_subtitle"); reg(workstandard_md, "workstandard", None)

    # Seit 0.26.1 liegt alles (Sprache, Snapshots, Reset) im Tab "Einstellungen".
    # Das Sprach-Dropdown wird hier nur angelegt (andere Tabs nutzen es als
    # Eingabe) und im Einstellungen-Tab gerendert.
    language_dropdown = gr.Dropdown(
        choices=_lang_choices(), value=DEFAULT_LANG, label=t(DEFAULT_LANG, "language_label"), render=False,
    )
    reg(language_dropdown, "label", "language_label")

    with gr.Tabs() as main_tabs:
        with gr.TabItem(t(DEFAULT_LANG, "tab1_title"), id="tab1") as tab1:
            reg(tab1, "label", "tab1_title")
            tab1_desc_md = gr.Markdown(t(DEFAULT_LANG, "tab1_desc", sr=WORKING_SAMPLE_RATE))
            reg(tab1_desc_md, "tab1_desc", None)
            with gr.Row():
                file_input = gr.File(
                    label=t(DEFAULT_LANG, "file_input_label"), file_count="multiple", file_types=["audio"],
                )
                reg(file_input, "label", "file_input_label")
                folder_input = gr.File(label=t(DEFAULT_LANG, "folder_input_label"), file_count="directory")
                reg(folder_input, "label", "folder_input_label")
                reference_input = gr.File(
                    label=t(DEFAULT_LANG, "reference_input_label"), file_count="multiple", file_types=["audio"],
                )
                reg(reference_input, "label", "reference_input_label")
            folder_path_input = gr.Textbox(
                label=t(DEFAULT_LANG, "folder_path_label"), placeholder=t(DEFAULT_LANG, "folder_path_placeholder"),
                info=t(DEFAULT_LANG, "folder_path_info"),
            )
            reg(folder_path_input, "label", "folder_path_label"); reg(folder_path_input, "placeholder", "folder_path_placeholder")
            reg(folder_path_input, "info", "folder_path_info")
            speaker_name_input = gr.Textbox(
                label=t(DEFAULT_LANG, "speaker_name_label"),
                placeholder=t(DEFAULT_LANG, "speaker_name_placeholder"),
            )
            reg(speaker_name_input, "label", "speaker_name_label")
            reg(speaker_name_input, "placeholder", "speaker_name_placeholder")
            reference_status = gr.Markdown("")
            reference_input.change(fn=handle_reference_set, inputs=[reference_input], outputs=[reference_status])
            with gr.Row():
                import_btn = gr.Button(t(DEFAULT_LANG, "import_btn"), variant="primary")
                reg(import_btn, "value", "import_btn")
                import_path_btn = gr.Button(t(DEFAULT_LANG, "import_path_btn"))
                reg(import_path_btn, "value", "import_path_btn")
                oneclick_btn = gr.Button(t(DEFAULT_LANG, "oneclick_btn"), variant="secondary")
                reg(oneclick_btn, "value", "oneclick_btn")
            import_log = gr.Textbox(label=t(DEFAULT_LANG, "log_label"), lines=8, interactive=False)
            reg(import_log, "label", "log_label")
            oneclick_desc_md = gr.Markdown(f"#### {t(DEFAULT_LANG, 'oneclick_title')}\n\n{t(DEFAULT_LANG, 'oneclick_desc')}")
            reg(oneclick_desc_md, "oneclick_desc", None)
            oneclick_log = gr.Textbox(label=t(DEFAULT_LANG, "oneclick_log_label"), lines=10, interactive=False)
            reg(oneclick_log, "label", "oneclick_log_label")
            with gr.Row():
                raw_refresh_btn = gr.Button(t(DEFAULT_LANG, "review_refresh_btn"), size="sm")
                reg(raw_refresh_btn, "value", "review_refresh_btn")
                raw_save_btn = gr.Button(t(DEFAULT_LANG, "review_save_btn"), size="sm", variant="primary")
                reg(raw_save_btn, "value", "review_save_btn")
            raw_table = gr.Dataframe(
                headers=[t(DEFAULT_LANG, "review_col_nr"), t(DEFAULT_LANG, "file_col"), t(DEFAULT_LANG, "review_col_delete")],
                label=t(DEFAULT_LANG, "raw_table_label"),
                datatype=["number", "str", "bool"],
                column_widths=["10%", "80%", "10%"],
                type="array", interactive=True,
                value=_raw_file_table(),
            )
            reg(raw_table, "label", "raw_table_label"); reg(raw_table, "headers3", None)
            import_btn.click(fn=handle_import, inputs=[file_input, folder_input], outputs=[import_log, raw_table])
            import_path_btn.click(fn=handle_import_path, inputs=[folder_path_input], outputs=[import_log, raw_table])
            raw_refresh_btn.click(fn=handle_raw_refresh, inputs=[], outputs=[raw_table])
            raw_save_btn.click(fn=handle_raw_save, inputs=[raw_table], outputs=[import_log, raw_table])

            _nav_row(None, "tab2")

        with gr.TabItem(t(DEFAULT_LANG, "tab2_title"), id="tab2") as tab2:
            reg(tab2, "label", "tab2_title")
            tab2_desc_md = gr.Markdown(t(DEFAULT_LANG, "tab2_desc"))
            reg(tab2_desc_md, "value", "tab2_desc")
            steps_group = gr.CheckboxGroup(
                choices=_steps_choices(DEFAULT_LANG), value=["separate", "denoise", "pausefill", "breath"],
                label=t(DEFAULT_LANG, "steps_label"), info=t(DEFAULT_LANG, "steps_info"),
            )
            reg(steps_group, "label", "steps_label"); reg(steps_group, "info", "steps_info"); reg(steps_group, "steps_choices", None)
            engine_radio = gr.Radio(
                [(t(DEFAULT_LANG, "engine_opt_demucs"), "demucs"),
                 (t(DEFAULT_LANG, "engine_opt_uvr"), "uvr")],
                value="uvr", label=t(DEFAULT_LANG, "engine_label"),
                info=t(DEFAULT_LANG, "engine_info"),
            )
            reg(engine_radio, "label", "engine_label"); reg(engine_radio, "info", "engine_info"); reg(engine_radio, "engine_choices", None)
            music_mode_radio = gr.Radio(
                [(t(DEFAULT_LANG, "music_mode_opt1"), "remove_music"),
                 (t(DEFAULT_LANG, "music_mode_opt2"), "cut_music_sections")],
                value="remove_music", label=t(DEFAULT_LANG, "music_mode_label"),
                info=t(DEFAULT_LANG, "music_mode_info"),
            )
            reg(music_mode_radio, "label", "music_mode_label"); reg(music_mode_radio, "info", "music_mode_info"); reg(music_mode_radio, "music_choices", None)
            demucs_btn = gr.Button(t(DEFAULT_LANG, "demucs_btn"), variant="primary")
            reg(demucs_btn, "value", "demucs_btn")
            demucs_log = gr.Textbox(label=t(DEFAULT_LANG, "log_label"), lines=8, interactive=False)
            reg(demucs_log, "label", "log_label")
            with gr.Row():
                processed_refresh_btn = gr.Button(t(DEFAULT_LANG, "review_refresh_btn"), size="sm")
                reg(processed_refresh_btn, "value", "review_refresh_btn")
                processed_save_btn = gr.Button(t(DEFAULT_LANG, "review_save_btn"), size="sm", variant="primary")
                reg(processed_save_btn, "value", "review_save_btn")
            processed_table = gr.Dataframe(
                headers=[t(DEFAULT_LANG, "review_col_nr"), t(DEFAULT_LANG, "file_col"), t(DEFAULT_LANG, "review_col_delete")],
                label=t(DEFAULT_LANG, "processed_table_label"),
                datatype=["number", "str", "bool"],
                column_widths=["10%", "80%", "10%"],
                type="array", interactive=True,
                value=_processed_table_rows(),
            )
            reg(processed_table, "label", "processed_table_label"); reg(processed_table, "headers3", None)
            demucs_btn.click(
                fn=handle_demucs_run, inputs=[steps_group, engine_radio, music_mode_radio],
                outputs=[demucs_log, processed_table],
            )
            processed_refresh_btn.click(fn=handle_processed_refresh, inputs=[], outputs=[processed_table])
            processed_save_btn.click(fn=handle_processed_save, inputs=[processed_table], outputs=[demucs_log, processed_table])

            _nav_row("tab1", "tab2b")

        with gr.TabItem(t(DEFAULT_LANG, "tab2b_title"), id="tab2b") as tab2b:
            reg(tab2b, "label", "tab2b_title")
            tab2b_desc_md = gr.Markdown(t(DEFAULT_LANG, "tab2b_desc"))
            reg(tab2b_desc_md, "value", "tab2b_desc")
            speaker_file_dd = gr.Dropdown(
                choices=_speaker_file_choices(), value=(_speaker_file_choices() or [None])[0],
                label=t(DEFAULT_LANG, "speaker_file_label"),
            )
            reg(speaker_file_dd, "label", "speaker_file_label")
            speaker_analyze_btn = gr.Button(t(DEFAULT_LANG, "speaker_analyze_btn"), variant="primary")
            reg(speaker_analyze_btn, "value", "speaker_analyze_btn")
            speaker_status = gr.Textbox(label=t(DEFAULT_LANG, "log_label"), lines=6, interactive=False)
            reg(speaker_status, "label", "log_label")
            speaker_slot_components = []
            speaker_checks = []
            for _k in range(SPEAKER_SLOTS):
                with gr.Group(visible=False) as _grp:
                    _title = gr.Markdown("")
                    with gr.Row():
                        _auds = [gr.Audio(label=f"{_k + 1}.{i + 1}", type="filepath", interactive=False,
                                          visible=False) for i in range(3)]
                    _cb = gr.Checkbox(label=t(DEFAULT_LANG, "speaker_target_cb"), value=False)
                    reg(_cb, "label", "speaker_target_cb")
                speaker_slot_components += [_grp, _title, *_auds, _cb]
                speaker_checks.append(_cb)
            speaker_apply_btn = gr.Button(t(DEFAULT_LANG, "speaker_apply_btn"), variant="primary")
            reg(speaker_apply_btn, "value", "speaker_apply_btn")
            speaker_auto_btn = gr.Button(t(DEFAULT_LANG, "speaker_auto_btn"))
            reg(speaker_auto_btn, "value", "speaker_auto_btn")
            speaker_foreign_table = gr.Dataframe(
                headers=[t(DEFAULT_LANG, "speaker_col_start"), t(DEFAULT_LANG, "speaker_col_end")],
                datatype=["number", "number"], type="array", interactive=False,
                label=t(DEFAULT_LANG, "speaker_foreign_label"), value=[],
            )
            reg(speaker_foreign_table, "label", "speaker_foreign_label")
            reg(speaker_foreign_table, "headers_speaker", None)
            _speaker_outputs = [speaker_status, *speaker_slot_components, speaker_foreign_table]
            speaker_analyze_btn.click(fn=handle_speaker_analyze, inputs=[speaker_file_dd], outputs=_speaker_outputs)
            speaker_auto_btn.click(fn=handle_speaker_auto, inputs=[speaker_file_dd], outputs=_speaker_outputs)
            speaker_file_dd.change(fn=handle_speaker_show, inputs=[speaker_file_dd], outputs=_speaker_outputs)
            speaker_apply_btn.click(fn=handle_speaker_apply, inputs=[speaker_file_dd, *speaker_checks],
                                    outputs=_speaker_outputs)
            tab2b.select(fn=handle_speaker_refresh, inputs=[], outputs=[speaker_file_dd])

            _nav_row("tab2", "tab3")

        with gr.TabItem(t(DEFAULT_LANG, "tab3_title"), id="tab3") as tab3:
            reg(tab3, "label", "tab3_title")
            tab3_desc_md = gr.Markdown(t(DEFAULT_LANG, "tab3_desc"))
            reg(tab3_desc_md, "value", "tab3_desc")
            input_language_dropdown = gr.Dropdown(
                choices=_input_lang_choices(DEFAULT_LANG), value=WHISPERX_LANGUAGE,
                label=t(DEFAULT_LANG, "input_language_label"),
            )
            reg(input_language_dropdown, "input_lang", None)
            device_choice = gr.Radio(
                [("GPU (CUDA)", "cuda"), ("CPU", "cpu")], value="cuda",
                label=t(DEFAULT_LANG, "device_choice_label"),
            )
            reg(device_choice, "label", "device_choice_label")
            segment_btn = gr.Button(t(DEFAULT_LANG, "segment_btn"), variant="primary")
            reg(segment_btn, "value", "segment_btn")
            roundtrip_tab3_btn = gr.Button(t(DEFAULT_LANG, "roundtrip_tab3_btn"))
            reg(roundtrip_tab3_btn, "value", "roundtrip_tab3_btn")
            segment_log = gr.Textbox(label=t(DEFAULT_LANG, "log_label"), lines=4, interactive=False)
            reg(segment_log, "label", "log_label")
            segment_event = segment_btn.click(
                fn=handle_segment_and_transcribe, inputs=[device_choice, input_language_dropdown],
                outputs=[segment_log],
            )

            _nav_row("tab2b", "tab4")

        with gr.TabItem(t(DEFAULT_LANG, "tab4_title"), id="tab4") as tab4:
            reg(tab4, "label", "tab4_title")
            tab4_desc_md = gr.Markdown(t(
                DEFAULT_LANG, "tab4_desc",
                nisqa_threshold=settings.get("NISQA_MOS_RED_THRESHOLD"),
                asr_threshold=settings.get("ASR_CONFIDENCE_RED_THRESHOLD"),
            ))
            reg(tab4_desc_md, "tab4_desc", None)
            review_entries = gr.State([])

            with gr.Row():
                review_refresh_btn = gr.Button(t(DEFAULT_LANG, "review_refresh_btn"), size="sm")
                reg(review_refresh_btn, "value", "review_refresh_btn")
                nisqa_score_btn = gr.Button(t(DEFAULT_LANG, "nisqa_score_btn"), size="sm")
                reg(nisqa_score_btn, "value", "nisqa_score_btn")
                roundtrip_btn = gr.Button(t(DEFAULT_LANG, "roundtrip_btn"), size="sm")
                reg(roundtrip_btn, "value", "roundtrip_btn")
                roundtrip_all_btn = gr.Button(t(DEFAULT_LANG, "roundtrip_all_btn"), size="sm")
                reg(roundtrip_all_btn, "value", "roundtrip_all_btn")
                review_save_btn = gr.Button(t(DEFAULT_LANG, "review_save_btn"), variant="primary", size="sm")
                reg(review_save_btn, "value", "review_save_btn")
            with gr.Row():
                reclip_btn = gr.Button(t(DEFAULT_LANG, "reclip_btn"), size="sm")
                reg(reclip_btn, "value", "reclip_btn")
                music_delete_btn = gr.Button(t(DEFAULT_LANG, "music_delete_btn"), size="sm")
                reg(music_delete_btn, "value", "music_delete_btn")
                clipcheck_btn = gr.Button(t(DEFAULT_LANG, "clipcheck_btn"), size="sm")
                reg(clipcheck_btn, "value", "clipcheck_btn")

            review_filter = gr.Dropdown(
                label=t(DEFAULT_LANG, "review_filter_label"),
                choices=_review_filter_choices(DEFAULT_LANG), value=lambda: _REVIEW_FILTER,
            )
            reg(review_filter, "review_filter", None)
            review_status = gr.Markdown("")
            selected_clip_filename = gr.State(None)
            pending_clip_filename = gr.State(None)  # Zwischenspeicher zwischen select()- und .then()-Schritt
            review_audio_player = gr.Audio(
                label=t(DEFAULT_LANG, "review_audio_label"), interactive=True, autoplay=True,
            )
            reg(review_audio_player, "label", "review_audio_label")
            with gr.Row():
                trim_apply_btn = gr.Button(t(DEFAULT_LANG, "trim_apply_btn"), size="sm")
                reg(trim_apply_btn, "value", "trim_apply_btn")
                trim_status = gr.Markdown("")
            asr_suggestion_box = gr.Textbox(
                label=t(DEFAULT_LANG, "asr_suggestion_label"), lines=2, interactive=False,
            )
            reg(asr_suggestion_box, "label", "asr_suggestion_label")
            asr_apply_btn = gr.Button(t(DEFAULT_LANG, "asr_apply_btn"), size="sm")
            reg(asr_apply_btn, "value", "asr_apply_btn")
            review_table = gr.Dataframe(
                headers=[
                    t(DEFAULT_LANG, "review_col_nr"), t(DEFAULT_LANG, "review_col_source"),
                    t(DEFAULT_LANG, "review_col_transcript"), t(DEFAULT_LANG, "review_col_play"),
                    t(DEFAULT_LANG, "review_col_nisqa"), t(DEFAULT_LANG, "review_col_whisper"),
                    t(DEFAULT_LANG, "review_col_music"), t(DEFAULT_LANG, "review_col_class"),
                    t(DEFAULT_LANG, "review_col_delete_icon"),
                ],
                datatype=["number", "str", "str", "str", "markdown", "markdown", "str", "markdown", "bool"],
                column_widths=["2.5%", "12%", "62.5%", "2%", "5.5%", "5.5%", "4%", "2.5%", "3.5%"],
                type="array", interactive=True, wrap=True, value=[],
            )
            reg(review_table, "headers6", None)

            review_refresh_btn.click(fn=handle_review_refresh, inputs=[], outputs=[review_entries, review_table])
            review_filter.change(
                fn=handle_review_filter, inputs=[review_filter, review_entries],
                outputs=[review_table, review_status],
            )
            nisqa_score_btn.click(
                fn=handle_nisqa_score_all, inputs=[], outputs=[review_entries, review_table, review_status],
            )
            roundtrip_btn.click(
                fn=handle_roundtrip_check, inputs=[], outputs=[review_entries, review_table, review_status],
            )
            roundtrip_all_btn.click(
                fn=handle_roundtrip_check_all, inputs=[], outputs=[review_entries, review_table, review_status],
            )
            clipcheck_btn.click(
                fn=handle_clipcheck, inputs=[], outputs=[review_entries, review_table, review_status],
            )
            music_delete_btn.click(
                fn=handle_delete_music_clips, inputs=[], outputs=[review_entries, review_table, review_status],
            )
            reclip_btn.click(
                fn=handle_reclip, inputs=[], outputs=[review_entries, review_table, review_status],
            )
            # Tab-3-Schaltflächen wirken direkt auf die Review-Tabelle von Tab 4:
            # nach dem Segmentieren wird sie automatisch geladen, der Round-Trip-
            # Check aus Tab 3 aktualisiert sie ebenfalls (kein 'Neu laden' nötig).
            segment_event.then(fn=handle_review_refresh, inputs=[], outputs=[review_entries, review_table])
            roundtrip_tab3_btn.click(
                fn=handle_roundtrip_check_tab3, inputs=[], outputs=[segment_log, review_entries, review_table],
            )
            review_save_btn.click(
                fn=handle_review_save, inputs=[review_table, review_entries],
                outputs=[review_entries, review_table, review_status],
            )
            review_table.select(
                # Schritt 1 — DIREKT am select()-Ereignis (nur dort bekommt die
                # Funktion die Klickposition SelectData): Player leeren und
                # gewünschten Clip vormerken. Siehe handle_review_select.
                fn=handle_review_select, inputs=[review_entries, review_table],
                outputs=[review_audio_player, pending_clip_filename],
            ).then(
                # Schritt 2 — per .then() nachgeschaltet, braucht KEINE
                # Klickdaten (liest nur den vorgemerkten State): lädt den Clip
                # in den inzwischen geleerten Player. Der zwischenzeitlich
                # leere Player setzt den Trimm-Zustand zurück (gegen die
                # klebenden Trimm-Grenzen beim Clip-Wechsel).
                fn=handle_review_load_pending, inputs=[pending_clip_filename],
                outputs=[review_audio_player, selected_clip_filename],
            ).then(
                # Schritt 3 — Round-Trip-Text des gewählten Clips anzeigen
                # (braucht ebenfalls keine Klickdaten).
                fn=handle_show_asr_suggestion, inputs=[selected_clip_filename, review_entries],
                outputs=[asr_suggestion_box],
            )
            asr_apply_btn.click(
                fn=handle_apply_asr_suggestion, inputs=[selected_clip_filename, review_entries, review_table],
                outputs=[review_status, review_table],
            )
            trim_apply_btn.click(
                fn=handle_trim_apply, inputs=[review_audio_player, selected_clip_filename, review_entries],
                outputs=[trim_status, review_entries, review_table],
            )

            oneclick_btn.click(
                fn=handle_oneclick,
                inputs=[file_input, folder_input, reference_input, speaker_name_input, device_choice, input_language_dropdown, folder_path_input],
                outputs=[oneclick_log, raw_table, processed_table, review_entries, review_table],
            )

            _nav_row("tab3", "tab5")

        with gr.TabItem(t(DEFAULT_LANG, "tab5_title"), id="tab5") as tab5:
            reg(tab5, "label", "tab5_title")
            tab5_desc_md = gr.Markdown(t(
                DEFAULT_LANG, "tab5_desc",
                xtts=EXPORT_SAMPLE_RATES["xtts"], rvc=EXPORT_SAMPLE_RATES["rvc"],
                lufs=settings.get("TARGET_LUFS"),
            ))
            reg(tab5_desc_md, "tab5_desc", None)

            dataset_summary_title_md = gr.Markdown(f"### {t(DEFAULT_LANG, 'dataset_summary_title')}")
            reg(dataset_summary_title_md, "dataset_summary_title_header", None)
            dataset_summary_refresh_btn = gr.Button(t(DEFAULT_LANG, "dataset_summary_refresh_btn"), size="sm")
            reg(dataset_summary_refresh_btn, "value", "dataset_summary_refresh_btn")
            dataset_summary_md = gr.Markdown(t(DEFAULT_LANG, "dataset_summary_empty"))
            dataset_summary_chart = gr.BarPlot(
                value=pd.DataFrame({"bucket": [], "count": []}), x="bucket", y="count",
                x_title=t(DEFAULT_LANG, "dataset_summary_chart_x"),
                y_title=t(DEFAULT_LANG, "dataset_summary_chart_y"),
                label=t(DEFAULT_LANG, "dataset_summary_chart_label"), height=220,
            )
            reg(dataset_summary_chart, "label", "dataset_summary_chart_label")
            dataset_summary_refresh_btn.click(
                fn=handle_dataset_summary_refresh, inputs=[language_dropdown],
                outputs=[dataset_summary_md, dataset_summary_chart],
            )

            export_perfect_btn = gr.Button(t(DEFAULT_LANG, "export_perfect_btn"), variant="primary")
            reg(export_perfect_btn, "value", "export_perfect_btn")
            export_btn = gr.Button(t(DEFAULT_LANG, "export_btn"))
            reg(export_btn, "value", "export_btn")
            export_split_btn = gr.Button(t(DEFAULT_LANG, "export_split_btn"))
            reg(export_split_btn, "value", "export_split_btn")
            export_log = gr.Textbox(label=t(DEFAULT_LANG, "log_label"), lines=8, interactive=False)
            reg(export_log, "label", "log_label")
            export_perfect_btn.click(
                fn=handle_export_perfect, inputs=[speaker_name_input], outputs=[export_log],
            )
            export_btn.click(
                fn=handle_export_run, inputs=[speaker_name_input], outputs=[export_log],
            )
            export_split_btn.click(
                fn=handle_export_split, inputs=[speaker_name_input], outputs=[export_log],
            )

            gr.Markdown("---")
            big_reset_desc_md = gr.Markdown(t(DEFAULT_LANG, "big_reset_desc"))
            reg(big_reset_desc_md, "value", "big_reset_desc")
            big_reset_btn = gr.Button(t(DEFAULT_LANG, "big_reset_btn"), variant="stop", size="lg")
            reg(big_reset_btn, "value", "big_reset_btn")
            with gr.Group(visible=False) as big_reset_box:
                big_reset_ask_md = gr.Markdown(t(DEFAULT_LANG, "big_reset_ask"))
                reg(big_reset_ask_md, "value", "big_reset_ask")
                big_reset_label = gr.Textbox(
                    label=t(DEFAULT_LANG, "snapshot_label_label"),
                    placeholder=t(DEFAULT_LANG, "snapshot_label_placeholder"),
                )
                reg(big_reset_label, "label", "snapshot_label_label"); reg(big_reset_label, "placeholder", "snapshot_label_placeholder")
                with gr.Row():
                    big_reset_yes_btn = gr.Button(t(DEFAULT_LANG, "big_reset_yes_btn"), variant="primary")
                    reg(big_reset_yes_btn, "value", "big_reset_yes_btn")
                    big_reset_no_btn = gr.Button(t(DEFAULT_LANG, "big_reset_no_btn"), variant="stop")
                    reg(big_reset_no_btn, "value", "big_reset_no_btn")
                    big_reset_cancel_btn = gr.Button(t(DEFAULT_LANG, "big_reset_cancel_btn"))
                    reg(big_reset_cancel_btn, "value", "big_reset_cancel_btn")
            big_reset_status = gr.Markdown("")

            def _big_reset_show():
                return gr.update(visible=True)

            def _big_reset_hide():
                return gr.update(visible=False)

            def _big_reset_run(with_snapshot, label):
                lines = []
                if with_snapshot:
                    lines.append(f"Snapshot: {create_snapshot(label or '')}")
                lines.append(reset_all())
                return gr.update(visible=False), "\n\n".join(lines).replace("\n", "  \n")

            big_reset_btn.click(fn=_big_reset_show, inputs=[], outputs=[big_reset_box])
            big_reset_cancel_btn.click(fn=_big_reset_hide, inputs=[], outputs=[big_reset_box])
            big_reset_yes_btn.click(
                fn=lambda label: _big_reset_run(True, label), inputs=[big_reset_label],
                outputs=[big_reset_box, big_reset_status],
            ).then(fn=None, inputs=None, outputs=None, js=_RELOAD_JS)
            big_reset_no_btn.click(
                fn=lambda: _big_reset_run(False, ""), inputs=[], outputs=[big_reset_box, big_reset_status],
            ).then(fn=None, inputs=None, outputs=None, js=_RELOAD_JS)

            # ---- Exporte zusammenführen (0.35.2) ----
            gr.Markdown("---")
            merge_desc_md = gr.Markdown(t(DEFAULT_LANG, "merge_desc"))
            reg(merge_desc_md, "value", "merge_desc")
            merge_sel = gr.CheckboxGroup(choices=_merge_choices(), label=t(DEFAULT_LANG, "merge_sel_label"))
            reg(merge_sel, "label", "merge_sel_label")
            merge_name = gr.Textbox(label=t(DEFAULT_LANG, "merge_name_label"), placeholder=t(DEFAULT_LANG, "speaker_name_placeholder"))
            reg(merge_name, "label", "merge_name_label"); reg(merge_name, "placeholder", "speaker_name_placeholder")
            with gr.Row():
                merge_refresh_btn = gr.Button(t(DEFAULT_LANG, "merge_refresh_btn"), size="sm")
                reg(merge_refresh_btn, "value", "merge_refresh_btn")
                merge_btn = gr.Button(t(DEFAULT_LANG, "merge_btn"), variant="primary")
                reg(merge_btn, "value", "merge_btn")
            merge_log = gr.Textbox(label=t(DEFAULT_LANG, "log_label"), lines=6, interactive=False)
            reg(merge_log, "label", "log_label")
            merge_refresh_btn.click(fn=handle_merge_refresh, inputs=[], outputs=[merge_sel])
            merge_btn.click(fn=handle_merge, inputs=[merge_sel, merge_name], outputs=[merge_log])

            # ---- Beenden (0.34.0) ----
            gr.Markdown("---")
            exit_desc_md = gr.Markdown(t(DEFAULT_LANG, "exit_desc"))
            reg(exit_desc_md, "value", "exit_desc")
            exit_btn = gr.Button(t(DEFAULT_LANG, "exit_btn"), variant="secondary", size="lg")
            reg(exit_btn, "value", "exit_btn")
            with gr.Group(visible=False) as exit_box:
                exit_ask_md = gr.Markdown(t(DEFAULT_LANG, "exit_ask"))
                reg(exit_ask_md, "value", "exit_ask")
                exit_label = gr.Textbox(
                    label=t(DEFAULT_LANG, "snapshot_label_label"),
                    placeholder=t(DEFAULT_LANG, "snapshot_label_placeholder"),
                )
                reg(exit_label, "label", "snapshot_label_label"); reg(exit_label, "placeholder", "snapshot_label_placeholder")
                with gr.Row():
                    exit_yes_btn = gr.Button(t(DEFAULT_LANG, "exit_yes_btn"), variant="primary")
                    reg(exit_yes_btn, "value", "exit_yes_btn")
                    exit_no_btn = gr.Button(t(DEFAULT_LANG, "exit_no_btn"), variant="stop")
                    reg(exit_no_btn, "value", "exit_no_btn")
                    exit_cancel_btn = gr.Button(t(DEFAULT_LANG, "exit_cancel_btn"))
                    reg(exit_cancel_btn, "value", "exit_cancel_btn")
            exit_status = gr.Markdown("")

            def _exit_click():
                """Ungesicherter Stand (und Löschen aktiv) -> Nachfrage; sonst direkt beenden."""
                ask = exit_cleanup.state() == "unsaved" and int(settings.get("CLEAN_ON_EXIT")) != 0
                if ask:
                    return gr.update(visible=True), ""
                return gr.update(visible=False), _exit_go(False)

            def _exit_go(force_delete):
                _schedule_quit(force_delete)
                keep = (int(settings.get("CLEAN_ON_EXIT")) == 0 and not force_delete) or \
                       (int(settings.get("CLEAN_ON_EXIT")) == 2 and exit_cleanup.state() == "unsaved" and not force_delete)
                return t(DEFAULT_LANG, "exit_bye_keep" if keep else "exit_bye_delete")

            def _exit_snapshot_go(label):
                snap = create_snapshot(label or "")
                return gr.update(visible=False), f"Snapshot: {snap}  \n" + _exit_go(False)

            exit_btn.click(fn=_exit_click, inputs=[], outputs=[exit_box, exit_status])
            exit_cancel_btn.click(fn=_big_reset_hide, inputs=[], outputs=[exit_box])
            exit_yes_btn.click(fn=_exit_snapshot_go, inputs=[exit_label], outputs=[exit_box, exit_status])
            exit_no_btn.click(fn=lambda: (gr.update(visible=False), _exit_go(True)), inputs=[], outputs=[exit_box, exit_status])

            _nav_row("tab4", None)

        with gr.TabItem(t(DEFAULT_LANG, "tab_settings_title"), id="tab_settings") as tab_settings:
            reg(tab_settings, "label", "tab_settings_title")
            settings_desc_md = gr.Markdown(t(DEFAULT_LANG, "settings_desc"))
            reg(settings_desc_md, "value", "settings_desc")

            general_header = gr.Markdown(f"### {t(DEFAULT_LANG, 'settings_group_general')}")
            reg(general_header, "settings_group_header", "general")
            language_dropdown.render()

            SETTINGS_ORDER = list(settings.SETTINGS_SPEC.keys())
            settings_inputs = {}
            settings_group_headers = {}
            SETTINGS_GROUPS = ["segmentation", "music", "speaker", "quality", "runs", "export"]
            grouped_names = {g: [] for g in SETTINGS_GROUPS}
            for _name, _spec in settings.SETTINGS_SPEC.items():
                grouped_names[_spec[4]].append(_name)

            for group in SETTINGS_GROUPS:
                header = gr.Markdown(f"### {t(DEFAULT_LANG, f'settings_group_{group}')}")
                settings_group_headers[group] = header
                reg(header, "settings_group_header", group)
                with gr.Row():
                    for name in grouped_names[group]:
                        default, min_v, max_v, step, _grp, precision = settings.SETTINGS_SPEC[name]
                        comp = gr.Number(
                            value=settings.get(name),
                            label=t(DEFAULT_LANG, f"setting_{name}_label"),
                            info=t(DEFAULT_LANG, f"setting_{name}_info"),
                            minimum=min_v, maximum=max_v, step=step, precision=precision,
                        )
                        reg(comp, "setting_label_info", name)
                        settings_inputs[name] = comp

            with gr.Row():
                settings_save_btn = gr.Button(t(DEFAULT_LANG, "settings_save_btn"), variant="primary")
                reg(settings_save_btn, "value", "settings_save_btn")
                settings_reset_btn = gr.Button(t(DEFAULT_LANG, "settings_reset_btn"))
                reg(settings_reset_btn, "value", "settings_reset_btn")
            settings_status = gr.Markdown("")

            def handle_settings_save(lang, *values):
                settings.set_values(dict(zip(SETTINGS_ORDER, values)))
                return (
                    t(lang, "settings_status_saved"),
                    t(lang, "tab4_desc",
                      nisqa_threshold=settings.get("NISQA_MOS_RED_THRESHOLD"),
                      asr_threshold=settings.get("ASR_CONFIDENCE_RED_THRESHOLD")),
                    t(lang, "tab5_desc",
                      xtts=EXPORT_SAMPLE_RATES["xtts"], rvc=EXPORT_SAMPLE_RATES["rvc"],
                      lufs=settings.get("TARGET_LUFS")),
                )

            def handle_settings_reset(lang):
                settings.reset_all()
                values = [settings.get(name) for name in SETTINGS_ORDER]
                return (
                    t(lang, "settings_status_reset"),
                    t(lang, "tab4_desc",
                      nisqa_threshold=settings.get("NISQA_MOS_RED_THRESHOLD"),
                      asr_threshold=settings.get("ASR_CONFIDENCE_RED_THRESHOLD")),
                    t(lang, "tab5_desc",
                      xtts=EXPORT_SAMPLE_RATES["xtts"], rvc=EXPORT_SAMPLE_RATES["rvc"],
                      lufs=settings.get("TARGET_LUFS")),
                    *values,
                )

            settings_save_btn.click(
                fn=handle_settings_save,
                inputs=[language_dropdown] + [settings_inputs[n] for n in SETTINGS_ORDER],
                outputs=[settings_status, tab4_desc_md, tab5_desc_md],
            )
            settings_reset_btn.click(
                fn=handle_settings_reset, inputs=[language_dropdown],
                outputs=[settings_status, tab4_desc_md, tab5_desc_md] + [settings_inputs[n] for n in SETTINGS_ORDER],
            )

            data_header = gr.Markdown(f"### {t(DEFAULT_LANG, 'settings_group_data')}")
            reg(data_header, "settings_group_header", "data")
            snapshot_desc_md = gr.Markdown(t(DEFAULT_LANG, "settings_snapshot_desc"))
            reg(snapshot_desc_md, "value", "settings_snapshot_desc")
            with gr.Row():
                snapshot_label = gr.Textbox(
                    label=t(DEFAULT_LANG, "snapshot_label_label"),
                    placeholder=t(DEFAULT_LANG, "snapshot_label_placeholder"), scale=3,
                )
                reg(snapshot_label, "label", "snapshot_label_label"); reg(snapshot_label, "placeholder", "snapshot_label_placeholder")
                snapshot_create_btn = gr.Button(t(DEFAULT_LANG, "snapshot_create_btn"), size="sm", scale=1)
                reg(snapshot_create_btn, "value", "snapshot_create_btn")
            with gr.Row():
                snapshot_dropdown = gr.Dropdown(
                    choices=list_snapshots(), label=t(DEFAULT_LANG, "snapshot_dropdown_label"), scale=3,
                )
                reg(snapshot_dropdown, "label", "snapshot_dropdown_label")
                snapshot_restore_btn = gr.Button(t(DEFAULT_LANG, "snapshot_restore_btn"), size="sm", scale=1)
                reg(snapshot_restore_btn, "value", "snapshot_restore_btn")
                snapshot_delete_btn = gr.Button(t(DEFAULT_LANG, "snapshot_delete_btn"), size="sm", scale=1)
                reg(snapshot_delete_btn, "value", "snapshot_delete_btn")
            snapshot_log = gr.Textbox(label=t(DEFAULT_LANG, "snapshot_log_label"), lines=2, interactive=False)
            reg(snapshot_log, "label", "snapshot_log_label")

            gr.Markdown("---")
            with gr.Row():
                reset_confirm = gr.Checkbox(label=t(DEFAULT_LANG, "reset_confirm_label"), scale=3)
                reg(reset_confirm, "label", "reset_confirm_label")
                reset_btn = gr.Button(t(DEFAULT_LANG, "reset_btn"), size="sm", variant="secondary", scale=1)
                reg(reset_btn, "value", "reset_btn")
            reset_log = gr.Textbox(label=t(DEFAULT_LANG, "reset_log_label"), lines=2, interactive=False)
            reg(reset_log, "label", "reset_log_label")

            gr.Markdown("---")
            runs_desc_md = gr.Markdown(t(DEFAULT_LANG, "runs_desc"))
            reg(runs_desc_md, "value", "runs_desc")
            with gr.Row():
                run_dropdown = gr.Dropdown(
                    choices=runs_mod.describe_runs(DATA_DIR), value=runs_mod.current_name(DATA_DIR),
                    label=t(DEFAULT_LANG, "runs_dropdown_label"), scale=3,
                )
                reg(run_dropdown, "label", "runs_dropdown_label")
                run_switch_btn = gr.Button(t(DEFAULT_LANG, "run_switch_btn"), size="sm", scale=1)
                reg(run_switch_btn, "value", "run_switch_btn")
                run_delete_btn = gr.Button(t(DEFAULT_LANG, "run_delete_btn"), size="sm", scale=1)
                reg(run_delete_btn, "value", "run_delete_btn")
            run_log = gr.Textbox(label=t(DEFAULT_LANG, "run_log_label"), lines=2, interactive=False)
            reg(run_log, "label", "run_log_label")

            def handle_run_switch(name):
                if not name:
                    return "-"
                try:
                    runs_mod.switch_run(DATA_DIR, name)
                    return f"Aktiver Lauf: {name}"
                except Exception as e:
                    return f"Fehler: {e}"

            def handle_run_delete(name):
                if not name:
                    return "-", gr.update()
                try:
                    runs_mod.delete_run(DATA_DIR, name)
                    msg = f"Lauf gelöscht: {name}"
                except Exception as e:
                    msg = f"Fehler: {e}"
                return msg, gr.update(choices=runs_mod.describe_runs(DATA_DIR), value=runs_mod.current_name(DATA_DIR))

            run_switch_btn.click(fn=handle_run_switch, inputs=[run_dropdown], outputs=[run_log]).then(
                fn=None, inputs=None, outputs=None, js=_RELOAD_JS)
            run_delete_btn.click(fn=handle_run_delete, inputs=[run_dropdown], outputs=[run_log, run_dropdown])

    reset_btn.click(
        fn=handle_reset, inputs=[reset_confirm],
        outputs=[
            reset_log, raw_table, processed_table,
            segment_log,
            review_entries, review_table, review_status,
            export_log,
        ],
    ).then(fn=None, inputs=[reset_confirm], outputs=None, js=_RELOAD_IF_JS)
    snapshot_create_btn.click(
        fn=handle_snapshot_create, inputs=[snapshot_label], outputs=[snapshot_log, snapshot_dropdown],
    )
    snapshot_restore_btn.click(
        fn=handle_snapshot_restore, inputs=[snapshot_dropdown], outputs=[snapshot_log, raw_table, processed_table],
    )
    snapshot_delete_btn.click(
        fn=handle_snapshot_delete, inputs=[snapshot_dropdown], outputs=[snapshot_log, snapshot_dropdown],
    )

    # -------------------------------------------------------------
    # Sprachwechsel: EIN Handler aktualisiert alle registrierten
    # Komponenten aus TR in der Reihenfolge ihrer Registrierung.
    # -------------------------------------------------------------
    def handle_language_change(lang):
        updates = []
        for component, kind, key in TR:
            if kind == "value":
                updates.append(gr.update(value=t(lang, key)))
            elif kind == "label":
                updates.append(gr.update(label=t(lang, key)))
            elif kind == "placeholder":
                updates.append(gr.update(placeholder=t(lang, key)))
            elif kind == "info":
                updates.append(gr.update(info=t(lang, key)))
            elif kind == "headers3":
                updates.append(gr.update(headers=[
                    t(lang, "review_col_nr"), t(lang, "file_col"), t(lang, "review_col_delete"),
                ]))
            elif kind == "headers6":
                updates.append(gr.update(headers=[
                    t(lang, "review_col_nr"), t(lang, "review_col_source"), t(lang, "review_col_transcript"),
                    t(lang, "review_col_play"), t(lang, "review_col_nisqa"), t(lang, "review_col_whisper"),
                    t(lang, "review_col_music"), t(lang, "review_col_class"), t(lang, "review_col_delete_icon"),
                ]))
            elif kind == "headers_speaker":
                updates.append(gr.update(headers=[t(lang, "speaker_col_start"), t(lang, "speaker_col_end")]))
            elif kind == "music_choices":
                updates.append(gr.update(choices=[
                    (t(lang, "music_mode_opt1"), "remove_music"),
                    (t(lang, "music_mode_opt2"), "cut_music_sections"),
                ]))
            elif kind == "steps_choices":
                updates.append(gr.update(choices=_steps_choices(lang)))
            elif kind == "review_filter":
                updates.append(gr.update(label=t(lang, "review_filter_label"), choices=_review_filter_choices(lang)))
            elif kind == "engine_choices":
                updates.append(gr.update(choices=[
                    (t(lang, "engine_opt_demucs"), "demucs"),
                    (t(lang, "engine_opt_uvr"), "uvr"),
                ]))
            elif kind == "input_lang":
                updates.append(gr.update(choices=_input_lang_choices(lang), label=t(lang, "input_language_label")))
            elif kind == "workstandard":
                updates.append(gr.update(value=t(
                    lang, "workstandard_line",
                    sr=WORKING_SAMPLE_RATE, xtts=EXPORT_SAMPLE_RATES["xtts"], rvc=EXPORT_SAMPLE_RATES["rvc"],
                )))
            elif kind == "oneclick_desc":
                updates.append(gr.update(value=f"#### {t(lang, 'oneclick_title')}\n\n{t(lang, 'oneclick_desc')}"))
            elif kind == "tab1_desc":
                updates.append(gr.update(value=t(lang, "tab1_desc", sr=WORKING_SAMPLE_RATE)))
            elif kind == "tab4_desc":
                updates.append(gr.update(value=t(
                    lang, "tab4_desc",
                    nisqa_threshold=settings.get("NISQA_MOS_RED_THRESHOLD"),
                    asr_threshold=settings.get("ASR_CONFIDENCE_RED_THRESHOLD"),
                )))
            elif kind == "tab5_desc":
                updates.append(gr.update(value=t(
                    lang, "tab5_desc",
                    xtts=EXPORT_SAMPLE_RATES["xtts"], rvc=EXPORT_SAMPLE_RATES["rvc"],
                    lufs=settings.get("TARGET_LUFS"),
                )))
            elif kind == "settings_group_header":
                updates.append(gr.update(value=f"### {t(lang, f'settings_group_{key}')}"))
            elif kind == "dataset_summary_title_header":
                updates.append(gr.update(value=f"### {t(lang, 'dataset_summary_title')}"))
            elif kind == "setting_label_info":
                updates.append(gr.update(
                    label=t(lang, f"setting_{key}_label"), info=t(lang, f"setting_{key}_info"),
                ))
        return updates

    language_dropdown.change(fn=handle_language_change, inputs=[language_dropdown], outputs=[c for c, _, _ in TR])


if __name__ == "__main__":
    import atexit
    import signal
    import sys

    _cleanup_done = {"done": False}

    def _reset_on_exit():
        # Läuft potenziell über mehrere Wege (atexit UND Signal-Handler) —
        # Flag verhindert doppeltes Ausführen/doppelte Log-Ausgabe.
        # Seit 0.34.0 entscheidet die Einstellung CLEAN_ON_EXIT (modules/exit_cleanup.py),
        # ob der aktive Lauf beim Beenden gelöscht wird (Standard: ja).
        if _cleanup_done["done"]:
            return
        _cleanup_done["done"] = True
        try:
            print("\n" + exit_cleanup.on_exit(force_delete=_QUIT["force_delete"]), flush=True)
        except Exception as e:
            print(f"[runs] Aufräumen beim Beenden übersprungen ({e})")

    def _signal_handler(signum, frame):
        # atexit allein reicht nicht zuverlässig: Gradio/Uvicorn beenden den
        # Prozess bei SIGINT (Strg+C) teils über einen schnellen Exit-Pfad,
        # der atexit-Hooks überspringt; bei SIGTERM (Terminal-/Fenster
        # schließen, kill) greift atexit standardmäßig gar nicht. Deshalb
        # hier explizit für beide Signale zuerst aufräumen, dann beenden.
        _reset_on_exit()
        sys.exit(0)

    prune_old_runs()  # ältere Läufe über RUNS_KEEP hinaus entfernen
    print(f"[runs] aktiver Lauf: {runs_mod.current_name(DATA_DIR)} "
          f"({len(runs_mod.list_runs(DATA_DIR)) - 1} ältere(r) Lauf/Läufe in data/runs)", flush=True)
    atexit.register(_reset_on_exit)
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    demo.launch()
