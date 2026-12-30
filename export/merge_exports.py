"""
Mehrere Exporte zu EINEM Datensatz zusammenführen (seit 0.35.2).

Anlass: Große Aufnahmemengen werden in mehreren Durchläufen verarbeitet; jeder Durchlauf erzeugt einen eigenen
Export-Ordner mit eigener metadata.csv. Hier werden die gewählten Ordner aus output/ zu einem neuen Ordner
output/<Name>_zusammen_<Datum>_<Zeit>/ vereint:
    XTTS/wavs/*.wav + XTTS/metadata.csv   (alle Zeilen aneinandergehängt)
    RVC/*.wav
    export_info.txt (Quellen, Anzahl, Minuten)
Erkannt werden Ordner aus "Perfekter Datensatz"/"Export aller Daten" (XTTS/, RVC/) und aus dem Export in zwei Ordner
(hochwertig/XTTS, hochwertig/RVC — zu_pruefen/ wird bewusst NICHT übernommen). Die Quell-Exporte bleiben unverändert.
Gleiche Dateinamen aus verschiedenen Exporten bekommen ein Suffix (-2, -3 ...), in XTTS und RVC gleich.
"""
import csv
import shutil
from datetime import datetime
from pathlib import Path

import soundfile as sf

from config import OUTPUT_DIR, LJSPEECH_METADATA_FILENAME, PROJECT_VERSION
from export.export_package import make_output_folder


def find_parts(folder: Path) -> dict:
    """{"xtts": Pfad|None, "rvc": Pfad|None} eines Export-Ordners."""
    folder = Path(folder)
    out = {"xtts": None, "rvc": None}
    for base in (folder, folder / "hochwertig"):
        if out["xtts"] is None and (base / "XTTS" / LJSPEECH_METADATA_FILENAME).exists():
            out["xtts"] = base / "XTTS"
        if out["rvc"] is None and (base / "RVC").is_dir() and any((base / "RVC").glob("*.wav")):
            out["rvc"] = base / "RVC"
    return out


def list_exports(base: Path = None) -> list:
    """Namen aller Ordner in output/, die einen XTTS- oder RVC-Teil haben (neueste zuerst)."""
    base = Path(base) if base else OUTPUT_DIR
    if not base.is_dir():
        return []
    names = [p.name for p in base.iterdir() if p.is_dir() and any(find_parts(p).values())]
    return sorted(names, reverse=True)


def _read_rows(meta: Path) -> list:
    with open(meta, "r", encoding="utf-8", newline="") as fh:
        return [r for r in csv.reader(fh, delimiter="|") if r]


def merge(folder_names: list, merged_name: str = "", base: Path = None, out_base: Path = None) -> dict:
    """Führt die benannten Export-Ordner (Namen unter output/) zusammen. Gibt ein Dict mit folder, xtts, rvc,
    xtts_s, rvc_s, renamed, sources, errors, notes zurück (folder None, wenn nichts zu tun war)."""
    base = Path(base) if base else OUTPUT_DIR
    res = {"folder": None, "xtts": 0, "rvc": 0, "xtts_s": 0.0, "rvc_s": 0.0, "renamed": 0,
           "sources": [], "errors": [], "notes": []}
    picked = []
    for n in folder_names or []:
        parts = find_parts(base / n)
        if any(parts.values()):
            picked.append((n, parts))
        else:
            res["notes"].append(f"{n}: enthält weder XTTS/ noch RVC/ — übersprungen")
    if len(picked) < 1:
        return res
    folder = make_output_folder(f"{(merged_name or '').strip() or 'Datensatz'}_zusammen", out_base or base)
    res["folder"] = folder
    (folder / "XTTS" / "wavs").mkdir(parents=True, exist_ok=True)
    (folder / "RVC").mkdir(parents=True, exist_ok=True)
    used, rows_out = set(), []
    for n, parts in picked:
        rows = _read_rows(parts["xtts"] / LJSPEECH_METADATA_FILENAME) if parts["xtts"] else []
        xnames = [r[0] for r in rows]
        rnames = [p.stem for p in sorted(parts["rvc"].glob("*.wav"))] if parts["rvc"] else []
        mapping = {}
        for nm in list(dict.fromkeys(xnames + rnames)):
            new, k = nm, 2
            while new in used:
                new = f"{nm}-{k}"
                k += 1
            used.add(new)
            mapping[nm] = new
            if new != nm:
                res["renamed"] += 1
        nx = nr = 0
        for r in rows:
            src = parts["xtts"] / "wavs" / f"{r[0]}.wav"
            if not src.exists():
                res["errors"].append(f"{n}/XTTS: {r[0]}.wav fehlt")
                continue
            shutil.copy2(src, folder / "XTTS" / "wavs" / f"{mapping[r[0]]}.wav")
            rows_out.append([mapping[r[0]]] + r[1:])
            nx += 1
            try:
                res["xtts_s"] += sf.info(str(src)).duration
            except Exception:
                pass
        for nm in rnames:
            src = parts["rvc"] / f"{nm}.wav"
            shutil.copy2(src, folder / "RVC" / f"{mapping[nm]}.wav")
            nr += 1
            try:
                res["rvc_s"] += sf.info(str(src)).duration
            except Exception:
                pass
        res["xtts"] += nx
        res["rvc"] += nr
        res["sources"].append(f"{n}: XTTS {nx}, RVC {nr}")
    with open(folder / "XTTS" / LJSPEECH_METADATA_FILENAME, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, delimiter="|", lineterminator="\n").writerows(rows_out)
    info = [f"Perfect Dataset GUI {PROJECT_VERSION} — zusammengeführter Datensatz",
            f"Erstellt: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"XTTS: {res['xtts']} Clips ({res['xtts_s'] / 60:.1f} min), RVC: {res['rvc']} Clips ({res['rvc_s'] / 60:.1f} min)",
            f"Umbenannt wegen gleicher Dateinamen: {res['renamed']}",
            "Quellen:", *[f"  {s}" for s in res["sources"]], *res["notes"]]
    if res["errors"]:
        info += ["Fehler:", *[f"  {e}" for e in res["errors"]]]
    (folder / "export_info.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    return res
