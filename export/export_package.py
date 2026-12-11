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
from export.export_dataset import export_xtts, export_rvc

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

    xtts, skipped, xerr = export_xtts(entries, folder / "XTTS")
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
    return result
