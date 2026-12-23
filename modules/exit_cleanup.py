"""
Aufräumen beim Beenden (seit 0.34.0).

Seit 0.26.2 blieb der aktive Lauf (data/runs/<Datum_Zeit>) beim Beenden erhalten und war beim nächsten
Start wieder da. Das führte dazu, dass unbemerkt alte Dateien (z. B. in Tab 1) im nächsten Lauf landeten.
Jetzt (Einstellung CLEAN_ON_EXIT) wird der aktive Lauf beim Beenden gelöscht, damit die GUI beim nächsten
Start sauber ist — außer er ist "gespeichert".

"Gespeichert" heißt: Nach der letzten Änderung im Lauf wurde ein Snapshot erstellt (Tab 5 / Einstellungen)
oder ein Export (Tab 5) durchgeführt. Das merkt sich eine kleine Markierungsdatei im Lauf-Ordner
(.pdg_saved.json). Wird danach noch etwas verändert (neue Datei, geänderter Text), gilt der Lauf wieder als
nicht gespeichert.

Ältere Läufe (RUNS_KEEP), Snapshots, output/, settings.json und logs/ werden nie angefasst.
"""
import json
import shutil
import time
from pathlib import Path

import config
from modules import runs

MARK = ".pdg_saved.json"


def _run_path(data_dir=None) -> Path:
    data_dir = Path(data_dir or config.DATA_DIR)
    name = runs.current_name(data_dir)
    return runs.runs_dir(data_dir) / name if name else None


def latest_mtime(run_path: Path) -> float:
    """Zeitpunkt der letzten Änderung einer Datei im Lauf (Markierungsdatei ausgenommen)."""
    best = 0.0
    for f in Path(run_path).rglob("*"):
        if f.name == MARK or not f.is_file():
            continue
        try:
            best = max(best, f.stat().st_mtime)
        except OSError:
            pass
    return best


def mark_saved(kind: str, data_dir=None) -> None:
    """Merkt sich, dass der aktive Lauf jetzt gesichert ist (kind: "snapshot" oder "export")."""
    rp = _run_path(data_dir)
    if rp is None or not rp.exists():
        return
    try:
        # +1 s Puffer: Dateisysteme mit grober Zeitauflösung sollen den Lauf nicht sofort wieder "geändert" nennen
        (rp / MARK).write_text(json.dumps({"kind": kind, "time": time.time() + 1.0}), encoding="utf-8")
    except OSError:
        pass


def state(data_dir=None) -> str:
    """"empty" (nichts drin), "saved" (nach der letzten Änderung gesichert) oder "unsaved"."""
    rp = _run_path(data_dir)
    if rp is None or not rp.exists() or not runs.run_has_content(rp):
        return "empty"
    mark = rp / MARK
    if mark.exists():
        try:
            t = float(json.loads(mark.read_text(encoding="utf-8")).get("time", 0))
        except Exception:
            t = 0.0
        if t >= latest_mtime(rp):
            return "saved"
    return "unsaved"


def delete_active_run(data_dir=None) -> str:
    """Löscht den aktiven Lauf samt Verweis data/current. Beim nächsten Start entsteht ein neuer, leerer Lauf."""
    data_dir = Path(data_dir or config.DATA_DIR)
    rp = _run_path(data_dir)
    if rp is None:
        return ""
    name = rp.name
    runs.current_link(data_dir).unlink(missing_ok=True)
    shutil.rmtree(rp, ignore_errors=True)
    return name


def on_exit(force_delete: bool = False, data_dir=None) -> str:
    """Wird beim Beenden aufgerufen (Strg+C, SIGTERM, atexit, Knopf). Gibt eine Meldung fürs Terminal zurück.
    force_delete=True: Der Lauf wird gelöscht, egal was CLEAN_ON_EXIT sagt (nach ausdrücklicher Bestätigung im Knopf-Dialog)."""
    from modules import settings
    data_dir = Path(data_dir or config.DATA_DIR)
    rp = _run_path(data_dir)
    if rp is None or not rp.exists():
        return "GUI wird beendet."
    st = state(data_dir)
    mode = int(settings.get("CLEAN_ON_EXIT"))
    if st == "empty":
        delete_active_run(data_dir)
        return "GUI wird beendet — aktiver Lauf ist leer, wird entfernt."
    if force_delete or mode == 1 or (mode == 2 and st == "saved"):
        name = delete_active_run(data_dir)
        return f"GUI wird beendet — aktiver Lauf {name} wurde gelöscht ({'gesichert' if st == 'saved' else 'NICHT gesichert'})."
    why = "CLEAN_ON_EXIT=0" if mode == 0 else "nicht gesichert (CLEAN_ON_EXIT=2)"
    return f"GUI wird beendet — Lauf {rp.name} bleibt erhalten ({why})."
