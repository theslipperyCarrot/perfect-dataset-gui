"""
Export als dauerhafter Ordner (seit 0.29.0) statt ZIP-Download:

  output/<Sprecher>_<YYYY-MM-DD>_<HHMMSS>/
      ungeschnitten/   bereinigte, ungeschnittene Version nur mit der Zielstimme
                       (eine WAV pro Quelldatei, Fremd-Sprecher-Abschnitte entfernt)
      RVC/             die Clips (WAV, direkt in diesem Ordner)
      XTTS/            wavs/ + metadata.csv (LJSpeech)
      export_info.txt  Version, Zeitpunkt, Anzahl, Hinweise

OUTPUT_DIR (config.py) liegt bewusst außerhalb von data/: Reset, Läufe und
Aufräumen berühren ihn nie, die Anwendung löscht dort nichts.
"""
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import OUTPUT_DIR, PROCESSED_DIR, PROJECT_VERSION
from modules import settings, speaker_select
from modules.segment_and_transcribe import load_manifest, apply_edge_fade
from export.export_dataset import export_xtts, export_rvc, _export_names

JOIN_FADE_S = 0.02  # kurzer Cosinus-Fade an jeder Schnittstelle (gegen Knacken)


def sanitize_name(s: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", (s or "").strip(), flags=re.UNICODE)
    return s.strip("_")


def make_output_folder(speaker_name: str, base: Path = None, now: datetime = None) -> Path:
    """Legt <base>/<Sprecher>_<Datum>_<Zeit>/ an (bei Namenskollision mit -2, -3 ...)."""
    base = Path(base) if base else OUTPUT_DIR
    now = now or datetime.now()
    name = f"{sanitize_name(speaker_name) or 'Sprecher'}_{now.strftime('%Y-%m-%d_%H%M%S')}"
    folder, n = base / name, 2
    while folder.exists():
        folder = base / f"{name}-{n}"
        n += 1
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def keep_intervals(total_s: float, foreign: list) -> list:
    """Komplement der fremden Intervalle: Liste (start, ende) der zu behaltenden
    Abschnitte in Sekunden (leere/zu kurze Stücke entfallen)."""
    keep, pos = [], 0.0
    for s, e in sorted((max(0.0, float(a)), min(total_s, float(b))) for a, b in foreign):
        if s > pos:
            keep.append((pos, s))
        pos = max(pos, e)
    if pos < total_s:
        keep.append((pos, total_s))
    return [(a, b) for a, b in keep if b - a > 0.05]


def cut_foreign(audio: np.ndarray, sr: int, foreign: list) -> np.ndarray:
    """Entfernt die fremden Abschnitte und setzt die übrigen Stücke mit kurzen
    Fades hintereinander."""
    total_s = len(audio) / sr
    pieces = []
    for a, b in keep_intervals(total_s, foreign):
        seg = audio[int(round(a * sr)): int(round(b * sr))]
        pieces.append(apply_edge_fade(seg, sr, JOIN_FADE_S) if len(foreign) else seg)
    return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)


def export_uncut(source_files: list, out_dir: Path) -> tuple:
    """Schreibt je Quelldatei eine bereinigte, ungeschnittene WAV nur mit der
    Zielstimme. Gibt (anzahl, hinweise) zurück."""
    out_dir.mkdir(parents=True, exist_ok=True)
    count, notes = 0, []
    for stem in source_files:
        src = PROCESSED_DIR / f"{stem}.wav"
        if not src.exists():
            notes.append(f"{stem}: bereinigte Datei fehlt in Tab 2 — übersprungen")
            continue
        audio, sr = sf.read(str(src), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        foreign = speaker_select.foreign_for_file(src.name)
        if foreign:
            audio = cut_foreign(audio, sr, foreign)
            removed = sum(e - s for s, e in foreign)
            notes.append(f"{stem}: {len(foreign)} fremde Abschnitt(e), {removed:.1f} s entfernt")
        else:
            res = speaker_select.load_analysis(src.stem)
            notes.append(f"{stem}: " + ("keine fremden Abschnitte" if res and res.get("confirmed")
                                        else "Sprecher-Auswahl nicht bestätigt — komplette Datei"))
        sf.write(str(out_dir / f"{stem}.wav"), audio, sr, subtype="PCM_16")
        count += 1
    return count, notes


def export_package(speaker_name: str = "", base: Path = None) -> dict:
    """Kompletter Export in einen neuen, dauerhaften Ordner. Gibt ein Dict mit
    folder, xtts, rvc, uncut, skipped_no_text, errors, notes zurück."""
    entries = load_manifest()
    result = {"folder": None, "xtts": 0, "rvc": 0, "uncut": 0, "skipped_no_text": 0, "errors": [], "notes": []}
    if not entries:
        return result
    folder = make_output_folder(speaker_name, base)
    result["folder"] = folder

    xtts, skipped, xerr = export_xtts(entries, folder / "XTTS", speaker_name=speaker_name)
    rvc, rerr = export_rvc(entries, folder / "RVC")
    result.update(xtts=xtts, rvc=rvc, skipped_no_text=skipped, errors=xerr + rerr)

    stems = []
    for e in entries:
        stem = Path(e.source_file).stem
        if stem not in stems:
            stems.append(stem)
    try:
        result["uncut"], result["notes"] = export_uncut(stems, folder / "ungeschnitten")
    except Exception as ex:
        result["errors"].append(f"ungeschnitten: {ex}")

    info = [
        f"Perfect Dataset GUI {PROJECT_VERSION}",
        f"Erstellt: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Sprecher: {speaker_name.strip() or '-'}",
        f"XTTS-Clips: {xtts} (ohne Text übersprungen: {skipped}), RVC-Clips: {rvc}, ungeschnittene Dateien: {result['uncut']}",
        f"Ziel-Lautstärke der Clips: {settings.get('TARGET_LUFS')} LUFS",
        "",
        "Ungeschnitten (je Quelldatei):",
        *[f"  {n}" for n in result["notes"]],
    ]
    if result["errors"]:
        info += ["", "Fehler:", *[f"  {x}" for x in result["errors"]]]
    (folder / "export_info.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    try:
        from modules import exit_cleanup
        exit_cleanup.mark_saved("export")      # 0.34.0: Lauf gilt nach dem Export als gesichert (Beenden ohne Nachfrage)
    except Exception:
        pass
    return result


def quality_score(e) -> float:
    """Rangwert eines Clips für den "perfekten Datensatz" (0.35.0): Round-Trip (Text passt zum Audio) zählt 70 %,
    NISQA (Audioqualität, 1–5 → 0–1) 30 %. Fehlt NISQA, zählt nur der Round-Trip."""
    rt = float(e.asr_confidence or 0.0)
    if e.nisqa_mos is None:
        return rt
    return 0.7 * rt + 0.3 * max(0.0, min(1.0, (float(e.nisqa_mos) - 1.0) / 4.0))


def select_best(entries: list, target_s: float) -> list:
    """Wählt die besten Clips bis ca. target_s Sekunden Gesamtlänge. Reihenfolge der Rückgabe = Eingabe.
    1) Passt alles hinein, werden alle genommen.
    2) Sonst bekommt jede Quelldatei ein Zeitbudget proportional zu ihrem Anteil an der Gesamtlänge
       (Vielfalt: nicht alles aus einer Aufnahme), darin zählt die Rangliste (quality_score).
    3) Übrige Budgets (Quellen mit zu wenig guten Clips) werden mit den global besten noch freien Clips aufgefüllt."""
    entries = list(entries)
    total = sum(e.duration_s for e in entries)
    if target_s <= 0 or total <= target_s:
        return entries
    by_src = {}
    for e in entries:
        by_src.setdefault(e.source_file, []).append(e)
    chosen, used = set(), 0.0
    for src, es in by_src.items():
        budget = target_s * sum(e.duration_s for e in es) / total
        acc = 0.0
        for e in sorted(es, key=lambda x: -quality_score(x)):
            if acc + e.duration_s <= budget:
                chosen.add(e.id)
                acc += e.duration_s
        used += acc
    for e in sorted(entries, key=lambda x: -quality_score(x)):
        if e.id not in chosen and used + e.duration_s <= target_s:
            chosen.add(e.id)
            used += e.duration_s
    return [e for e in entries if e.id in chosen]


def export_perfect(speaker_name: str = "", base: Path = None, xtts_min: float = None, rvc_min: float = None) -> dict:
    """"Perfekter Datensatz" (0.35.0): nur Clips der Klasse hochwertig (oneclick.classify), begrenzt auf eine
    sinnvolle Gesamtmenge — XTTS PERFECT_XTTS_MIN Minuten, RVC PERFECT_RVC_MIN Minuten (RVC ist eine Teilmenge der
    XTTS-Auswahl, also die jeweils besten). Ordner output/<Sprecher>_<Datum>_<Zeit>/{XTTS,RVC}/ + export_info.txt.
    Dateinummern entsprechen der Spalte # in Tab 4."""
    from modules import oneclick
    entries = load_manifest()
    result = {"folder": None, "available": 0, "available_s": 0.0, "xtts": 0, "xtts_s": 0.0, "rvc": 0, "rvc_s": 0.0,
              "xtts_limit_min": 0.0, "rvc_limit_min": 0.0, "review": 0, "errors": [], "notes": []}
    if not entries:
        return result
    xtts_min = float(settings.get("PERFECT_XTTS_MIN") if xtts_min is None else xtts_min)
    rvc_min = float(settings.get("PERFECT_RVC_MIN") if rvc_min is None else rvc_min)
    result["xtts_limit_min"], result["rvc_limit_min"] = xtts_min, rvc_min
    good = [e for e in entries if oneclick.classify(e)[0] == "hochwertig"]
    result["review"] = len(entries) - len(good)
    result["available"], result["available_s"] = len(good), sum(e.duration_s for e in good)
    if not good:
        return result
    names = _export_names(entries)
    xs = select_best(good, xtts_min * 60.0)
    rs = select_best(xs, rvc_min * 60.0)
    folder = make_output_folder(speaker_name, base)
    result["folder"] = folder
    _x, _skipped, xerr = export_xtts(xs, folder / "XTTS", names=names, speaker_name=speaker_name)
    _r, rerr = export_rvc(rs, folder / "RVC", names=names)
    result["errors"] = xerr + rerr
    result.update(xtts=len(xs), xtts_s=sum(e.duration_s for e in xs), rvc=len(rs), rvc_s=sum(e.duration_s for e in rs))
    info = [
        f"Perfect Dataset GUI {PROJECT_VERSION} — Perfekter Datensatz",
        f"Erstellt: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Sprecher: {speaker_name.strip() or '-'}",
        f"Verfügbar (hochwertig): {result['available']} Clips ({result['available_s'] / 60:.1f} min); "
        f"nicht hochwertig (nicht exportiert): {result['review']}",
        f"XTTS: {result['xtts']} Clips ({result['xtts_s'] / 60:.1f} min), begrenzt auf {xtts_min:g} min",
        f"RVC: {result['rvc']} Clips ({result['rvc_s'] / 60:.1f} min), begrenzt auf {rvc_min:g} min",
        f"XTTS-Training (xtts-finetune-webui): XTTS/metadata_train.csv + metadata_eval.csv ({settings.get('XTTS_EVAL_PERCENT'):g} % Eval) + lang.txt",
        f"Auswahl: Rangwert = 0,7 × Round-Trip + 0,3 × NISQA; Budget je Quelldatei proportional zur Länge.",
        f"Schwelle hochwertig: Round-Trip >= {settings.get('ONECLICK_GOOD_MIN_SCORE'):.2f}",
        f"Ziel-Lautstärke der Clips: {settings.get('TARGET_LUFS')} LUFS",
    ]
    if result["errors"]:
        info += ["", "Fehler:", *[f"  {x}" for x in result["errors"]]]
    (folder / "export_info.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    try:
        from modules import exit_cleanup
        exit_cleanup.mark_saved("export")
    except Exception:
        pass
    return result


def export_split(speaker_name: str = "", base: Path = None) -> dict:
    """One-Click-Export (0.32.0): zwei getrennte Datensätze in einem Ordner
        output/<Sprecher>_<Datum>_<Zeit>/
            hochwertig/   XTTS/ + RVC/   (Round-Trip >= ONECLICK_GOOD_MIN_SCORE, kein ♪, Text vorhanden)
            zu_pruefen/   XTTS/ + RVC/ + pruefliste.csv (Grund je Clip)
            ungeschnitten/, export_info.txt
    Die Clip-Nummern im Dateinamen entsprechen der Spalte "#" in Tab 4. Gibt ein Dict wie
    export_package zurück, dazu "good" / "review" (Anzahl) und "review_reasons" (Zähler)."""
    import csv
    from modules import oneclick
    entries = load_manifest()
    result = {"folder": None, "good": 0, "review": 0, "uncut": 0, "errors": [], "notes": [],
              "review_reasons": {}, "good_s": 0.0, "review_s": 0.0}
    if not entries:
        return result
    folder = make_output_folder(speaker_name, base)
    result["folder"] = folder
    names = _export_names(entries)
    buckets = {"hochwertig": [], "zu_pruefen": []}
    reasons_by_id = {}
    for e in entries:
        bucket, reasons = oneclick.classify(e)
        buckets[bucket].append(e)
        if reasons:
            reasons_by_id[e.id] = reasons
            for r in reasons:
                if r.startswith("♪"):
                    key = "♪ Musik im Original"
                elif r.startswith("Fremdstimme"):
                    key = "Fremdstimme"
                elif r.startswith("Round-Trip nicht"):
                    key = "Round-Trip nicht bewertet"
                elif r.startswith("Round-Trip"):
                    key = "Round-Trip zu niedrig"
                else:
                    key = r
                result["review_reasons"][key] = result["review_reasons"].get(key, 0) + 1
    for bucket, ents in buckets.items():
        if not ents:
            continue
        sub = folder / bucket
        _x, skipped, xerr = export_xtts(ents, sub / "XTTS", names=names, speaker_name=speaker_name)
        _r, rerr = export_rvc(ents, sub / "RVC", names=names)
        result["errors"] += xerr + rerr
        key = "good" if bucket == "hochwertig" else "review"
        result[key] = len(ents)
        result[key + "_s"] = sum(e.duration_s for e in ents)
    if buckets["zu_pruefen"]:
        with open(folder / "zu_pruefen" / "pruefliste.csv", "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh, delimiter=";", lineterminator="\n")
            w.writerow(["Datei", "Quelle", "Start_s", "Ende_s", "RoundTrip", "NISQA", "Gründe", "Text", "ASR-Text"])
            for e in buckets["zu_pruefen"]:
                w.writerow([names[e.id] + ".wav", e.source_file, f"{e.start_s:.2f}", f"{e.end_s:.2f}",
                            "" if e.asr_confidence is None else f"{e.asr_confidence:.2f}",
                            "" if e.nisqa_mos is None else f"{e.nisqa_mos:.2f}",
                            "; ".join(reasons_by_id.get(e.id, [])), e.text, e.asr_text or ""])
    stems = []
    for e in entries:
        stem = Path(e.source_file).stem
        if stem not in stems:
            stems.append(stem)
    try:
        result["uncut"], result["notes"] = export_uncut(stems, folder / "ungeschnitten")
    except Exception as ex:
        result["errors"].append(f"ungeschnitten: {ex}")

    def _min(sec):
        return f"{sec / 60:.1f} min"
    info = [
        f"Perfect Dataset GUI {PROJECT_VERSION} — One-Click-Export",
        f"Erstellt: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Sprecher: {speaker_name.strip() or '-'}",
        f"Schwelle hochwertig: Round-Trip >= {settings.get('ONECLICK_GOOD_MIN_SCORE'):.2f}"
        + (", ohne ♪" if int(settings.get("ONECLICK_MUSIC_TO_REVIEW")) == 1 else ""),
        f"hochwertig: {result['good']} Clips ({_min(result['good_s'])})",
        f"zu_pruefen: {result['review']} Clips ({_min(result['review_s'])})",
        *[f"  Grund {k}: {v}" for k, v in sorted(result["review_reasons"].items())],
        f"Ziel-Lautstärke der Clips: {settings.get('TARGET_LUFS')} LUFS",
        "",
        "Hinweis: Die Nummern im Dateinamen entsprechen der Spalte # in Tab 4 beim Export.",
        "Ungeschnitten (je Quelldatei):",
        *[f"  {n}" for n in result["notes"]],
    ]
    if result["errors"]:
        info += ["", "Fehler:", *[f"  {x}" for x in result["errors"]]]
    (folder / "export_info.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    try:
        from modules import exit_cleanup
        exit_cleanup.mark_saved("export")      # 0.34.0: Lauf gilt nach dem Export als gesichert (Beenden ohne Nachfrage)
    except Exception:
        pass
    return result
