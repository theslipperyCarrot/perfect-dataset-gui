"""
Reset (seit 0.26.2): statt die Zwischenergebnisse zu LÖSCHEN, wird ein neuer,
leerer Lauf (data/runs/<Datum_Zeit>/) angelegt und aktiv geschaltet. Der bisherige
Lauf bleibt als "automatischer Snapshot" erhalten und lässt sich in den
Einstellungen wieder aktivieren. Wie viele ältere Läufe aufbewahrt werden,
steuert die Einstellung RUNS_KEEP (0 = ältere sofort löschen, wie früher).
Ein bisher aktiver LEERER Lauf wird beim Anlegen des neuen entfernt.
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA_DIR
from modules import runs, settings


def reset_all() -> str:
    """Neuer Lauf. Gibt eine kurze Zusammenfassung zurück."""
    keep = int(settings.get("RUNS_KEEP"))
    old = runs.current_name(DATA_DIR)
    old_has = bool(old) and runs.run_has_content(runs.runs_dir(DATA_DIR) / old)
    name = runs.new_run(DATA_DIR, keep_old=keep)
    lines = [f"Neuer Lauf: {name}"]
    if old_has:
        if old in runs.list_runs(DATA_DIR):
            lines.append(f"Bisheriger Lauf bleibt erhalten: {old}")
        else:
            lines.append(f"Bisheriger Lauf gelöscht (RUNS_KEEP={keep}): {old}")
    return "\n".join(lines)


def prune_old_runs() -> list:
    return runs.prune(DATA_DIR, int(settings.get("RUNS_KEEP")))
