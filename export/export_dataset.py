"""
Export der freigegebenen Clips in beide Zielformate:

  - XTTS: LJSpeech-Struktur
        data/export/xtts/wavs/<clip_id>.wav   (22050 Hz, Mono)
        data/export/xtts/metadata.csv         (clip_id|text|text)
  - RVC: reine Audio-Sammlung, kein Text nötig (RVC-Training ist
    unsupervised bzgl. Transkript)
        data/export/rvc/wavs/<clip_id>.wav    (40000 Hz, Mono)

Nur Clips mit approved == True werden exportiert.
"""
import csv
import random
import re
import sys
import warnings
from pathlib import Path
from dataclasses import dataclass

import soundfile as sf
import librosa
import numpy as np
import pyloudnorm as pyln

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import SEGMENTS_DIR, EXPORT_DIR, EXPORT_SAMPLE_RATES, LJSPEECH_METADATA_FILENAME, PEAK_LIMIT
from modules import settings
from modules.segment_and_transcribe import ClipEntry, load_manifest

XTTS_DIR = EXPORT_DIR / "xtts"
XTTS_WAVS_DIR = XTTS_DIR / "wavs"
RVC_DIR = EXPORT_DIR / "rvc"
RVC_WAVS_DIR = RVC_DIR / "wavs"


@dataclass
class ExportSummary:
    xtts_count: int = 0
    rvc_count: int = 0
    skipped_no_text: int = 0
    errors: list = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []


def _normalize_loudness(audio: np.ndarray, sr: int, target_lufs: float = None) -> np.ndarray:
    """Normalisiert auf eine einheitliche LUFS-Lautstärke, mit Peak-Limiting
    gegen Clipping. Bei (quasi) Stille ist integrated_loudness -inf — in dem
    Fall bleibt der Clip unverändert, statt mit einem Fantasie-Gain
    hochgerechnet zu werden. target_lufs: None -> aktuelle Einstellung aus
    dem Einstellungen-Tab."""
    if target_lufs is None:
        target_lufs = settings.get("TARGET_LUFS")
    meter = pyln.Meter(sr)
    try:
        loudness = meter.integrated_loudness(audio)
    except Exception:
        return audio  # z.B. Clip zu kurz für die LUFS-Messung -> unverändert lassen
    if not np.isfinite(loudness):
        return audio

    with warnings.catch_warnings():
        # pyloudnorm warnt bei Spitzen > 1.0 ("Possible clipped samples in output") — die fangen wir direkt danach selbst ab
        warnings.simplefilter("ignore")
        normalized = pyln.normalize.loudness(audio, loudness, target_lufs)

    peak = np.max(np.abs(normalized))
    if peak > PEAK_LIMIT:
        normalized = normalized * (PEAK_LIMIT / peak)

    return normalized


def _resample_and_write(source_path: Path, target_path: Path, target_sr: int):
    audio, sr = sf.read(str(source_path))
    if sr != target_sr:
        audio = librosa.resample(audio.astype("float32"), orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    audio = _normalize_loudness(audio.astype("float32"), sr)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(target_path), audio, target_sr, subtype="PCM_16")


def _approved_entries() -> list[ClipEntry]:
    """Alles, was noch im Manifest steht, gilt als freigegeben — Löschen im
    Review-Tab entfernt einen Clip direkt aus dem Manifest (siehe app.py)."""
    return load_manifest()


def _export_names(entries: list[ClipEntry]) -> dict:
    """Dateiname (ohne .wav) je Clip im Export: <Quelldatei>_<Nr>, wobei Nr die
    1-basierte Position in der Clip-Liste ist — dieselbe Zahl wie in der Spalte
    '#' der Review-Tabelle (vorher: interne Clip-ID, die bei 000 anfängt)."""
    return {e.id: f"{Path(e.source_file).stem}_{pos:03d}" for pos, e in enumerate(entries, start=1)}


def _clear_wavs(directory: Path):
    """Entfernt alte .wav-Dateien eines früheren Exports, damit dort keine
    veralteten oder (nach Umbenennung) doppelten Clips liegen bleiben."""
    if directory.exists():
        for f in directory.glob("*.wav"):
            f.unlink()


def run_language(default: str = "de") -> str:
    """Sprache der letzten Transkription (vom Segmentieren in language.txt im Lauf abgelegt), sonst default."""
    try:
        from config import CURRENT_RUN_DIR
        v = (Path(CURRENT_RUN_DIR) / "language.txt").read_text(encoding="utf-8").strip()
        return v or default
    except Exception:
        return default


def _clean_text(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\s*\|\s*", ", ", t or "")).strip()


def split_train_eval(rows: list, eval_percent: float = None, seed: int = 1234) -> tuple:
    """Teilt [(name, text), ...] reproduzierbar in (train, eval). Eval = eval_percent % (mindestens 1 Zeile ab 2 Zeilen)."""
    if eval_percent is None:
        eval_percent = float(settings.get("XTTS_EVAL_PERCENT"))
    rows = list(rows)
    if len(rows) < 2:
        return rows, list(rows)          # ein einziger Clip: Eval = derselbe (das Training verlangt eine Eval-Liste)
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    n_eval = min(len(rows) - 1, max(1, int(len(rows) * eval_percent / 100.0)))
    ev = set(idx[:n_eval])
    return [r for i, r in enumerate(rows) if i not in ev], [r for i, r in enumerate(rows) if i in ev]


def write_train_eval(xtts_dir: Path, rows: list, speaker_name: str = "", language: str = None, eval_percent: float = None) -> tuple:
    """Schreibt metadata_train.csv, metadata_eval.csv und lang.txt im Format der xtts-finetune-webui / Coqui-Formatter "coqui":
    Kopfzeile "audio_file|text|speaker_name", Trenner "|", audio_file relativ zum Ordner ("wavs/<name>.wav"), Feldinhalte nach
    CSV-Regeln (Anführungszeichen im Text werden wie bei pandas.to_csv verdoppelt/umschlossen). rows: [(name, text), ...]."""
    xtts_dir = Path(xtts_dir)
    spk = re.sub(r"[^\w\-]+", "_", (speaker_name or "").strip(), flags=re.UNICODE).strip("_") or "speaker"
    clean = [(n, _clean_text(t)) for n, t in rows if _clean_text(t)]
    train, ev = split_train_eval(clean, eval_percent)
    for fname, part in (("metadata_train.csv", train), ("metadata_eval.csv", ev)):
        with open(xtts_dir / fname, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="|", lineterminator="\n")
            w.writerow(["audio_file", "text", "speaker_name"])
            w.writerows([[f"wavs/{n}.wav", t, spk] for n, t in part])
    (xtts_dir / "lang.txt").write_text((language or run_language()) + "\n", encoding="utf-8")
    return len(train), len(ev)


def export_xtts(entries: list[ClipEntry], xtts_dir: Path = None, names: dict = None,
                speaker_name: str = "", language: str = None) -> tuple[int, int, list[str]]:
    """Gibt (exportiert, ohne_text_übersprungen, fehler) zurück. xtts_dir (seit
    0.29.0): Zielordner; Standard = data/current/export/xtts. Seit 0.35.3 zusätzlich metadata_train.csv,
    metadata_eval.csv und lang.txt (Format der xtts-finetune-webui); metadata.csv (LJSpeech) bleibt."""
    xtts_dir = Path(xtts_dir) if xtts_dir else XTTS_DIR
    XTTS_WAVS_DIR = xtts_dir / "wavs"
    XTTS_WAVS_DIR.mkdir(parents=True, exist_ok=True)
    _clear_wavs(XTTS_WAVS_DIR)
    names = names or _export_names(entries)  # names (0.32.0): Nummerierung der Gesamtliste beibehalten
    target_sr = EXPORT_SAMPLE_RATES["xtts"]

    rows = []
    skipped = 0
    errors = []
    for e in entries:
        if not e.text or not e.text.strip():
            skipped += 1
            continue
        source_path = SEGMENTS_DIR / e.clip_filename
        target_path = XTTS_WAVS_DIR / f"{names[e.id]}.wav"
        try:
            _resample_and_write(source_path, target_path, target_sr)
            rows.append([names[e.id], e.text.strip(), e.text.strip()])
        except Exception as ex:
            errors.append(f"{names[e.id]}: {ex}")

    metadata_path = xtts_dir / LJSPEECH_METADATA_FILENAME
    with open(metadata_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="|", lineterminator="\n")
        writer.writerows(rows)
    write_train_eval(xtts_dir, [(r[0], r[1]) for r in rows], speaker_name, language)

    return len(rows), skipped, errors


def export_rvc(entries: list[ClipEntry], rvc_wavs_dir: Path = None, names: dict = None) -> tuple[int, list[str]]:
    """rvc_wavs_dir (seit 0.29.0): Ordner, in den die WAVs direkt geschrieben werden."""
    RVC_WAVS_DIR = Path(rvc_wavs_dir) if rvc_wavs_dir else globals()["RVC_WAVS_DIR"]
    RVC_WAVS_DIR.mkdir(parents=True, exist_ok=True)
    _clear_wavs(RVC_WAVS_DIR)
    names = names or _export_names(entries)
    target_sr = EXPORT_SAMPLE_RATES["rvc"]

    count = 0
    errors = []
    for e in entries:
        source_path = SEGMENTS_DIR / e.clip_filename
        target_path = RVC_WAVS_DIR / f"{names[e.id]}.wav"
        try:
            _resample_and_write(source_path, target_path, target_sr)
            count += 1
        except Exception as ex:
            errors.append(f"{names[e.id]}: {ex}")

    return count, errors


def export_all() -> ExportSummary:
    entries = _approved_entries()
    xtts_count, skipped, xtts_errors = export_xtts(entries)
    rvc_count, rvc_errors = export_rvc(entries)
    return ExportSummary(
        xtts_count=xtts_count,
        rvc_count=rvc_count,
        skipped_no_text=skipped,
        errors=xtts_errors + rvc_errors,
    )
