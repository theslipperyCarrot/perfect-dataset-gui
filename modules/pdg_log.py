"""
Dauerhaftes Log: alles, was in der GUI-Konsole ausgegeben wird, landet
zusätzlich (mit Zeitstempel) in logs/pdg_JJJJ-MM-TT_HHMMSS.log im Projektordner (seit 0.26.1 je GUI-Start eine
eigene Datei; vorher wurden Läufe desselben Tages angehängt).

Hintergrund: Die [segment]-/[reclip]-/[roundtrip]-Meldungen liefen bisher
nur ins Terminal und waren nach dem Schließen weg — bei Fehlschnitten fehlte
dadurch genau die Information, anhand der sich die Ursache eingrenzen lässt
(rohe Wortzeiten vs. tatsächlicher Schnitt, Scores, Einstellungen).

Funktionsweise: install() ersetzt sys.stdout/sys.stderr des GUI-Prozesses
durch einen Tee, der alles unverändert weiterreicht und zusätzlich in die
Logdatei schreibt. Die Worker-Subprozesse (Tab 3, Round-Trip, Neu-Zuschnitt)
geben ihre Ausgabe an den GUI-Prozess weiter, der sie per print() ausgibt —
sie landen damit automatisch ebenfalls im Log. Fortschritts-Balken (tqdm
mit \\r) werden in der Datei auf ihren Endstand reduziert; ANSI-Farbcodes
entfernt. Das Log ist ein Hilfsmittel: jeder Fehler beim Schreiben wird
verschluckt und beeinträchtigt die GUI nie. Logs älter als KEEP_DAYS Tage
werden beim Start gelöscht. logs/ steht in der .gitignore (enthält
Dateinamen und Transkripttext — nichts davon gehört ins Repo).
"""
import datetime
import re
import sys
import threading
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

LOG_DIR = config.BASE_DIR / "logs"
KEEP_DAYS = 14

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_installed = False


class _Tee:
    def __init__(self, stream, fh, lock):
        self._stream = stream
        self._fh = fh
        self._lock = lock
        self._at_line_start = True

    def write(self, data):
        n = self._stream.write(data)
        try:
            self._log(data)
        except Exception:
            pass  # Logging darf nie die GUI stören
        return n

    def _log(self, data: str):
        if not data:
            return
        data = _ANSI_RE.sub("", data)
        with self._lock:
            parts = data.split("\n")
            for idx, part in enumerate(parts):
                is_last = idx == len(parts) - 1
                if "\r" in part:
                    part = part.rsplit("\r", 1)[-1]  # nur Endstand eines Fortschrittsbalkens
                if part:
                    if self._at_line_start:
                        self._fh.write(time.strftime("%H:%M:%S ") + part)
                    else:
                        self._fh.write(part)
                    self._at_line_start = False
                if not is_last:
                    if not self._at_line_start:
                        self._fh.write("\n")
                    self._at_line_start = True
            self._fh.flush()

    def flush(self):
        try:
            self._stream.flush()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _prune_old_logs():
    cutoff = time.time() - KEEP_DAYS * 86400
    for f in LOG_DIR.glob("pdg_*.log"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
        except Exception:
            pass


def install() -> Path | None:
    """Schaltet das Datei-Logging ein (einmalig pro Prozess). Gibt den Pfad
    der Logdatei zurück, oder None, falls sie nicht angelegt werden konnte."""
    global _installed
    if _installed:
        return None
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        _prune_old_logs()
        path = LOG_DIR / f"pdg_{datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S')}.log"
        fh = open(path, "a", encoding="utf-8", errors="replace")
        lock = threading.Lock()
        sys.stdout = _Tee(sys.stdout, fh, lock)
        sys.stderr = _Tee(sys.stderr, fh, lock)
        _installed = True
        print(f"=== Perfect Dataset GUI {config.PROJECT_VERSION} gestartet "
              f"({datetime.datetime.now().isoformat(timespec='seconds')}) — Log: {path} ===")
        return path
    except Exception as e:
        print(f"[log] Datei-Logging nicht verfügbar ({e}) — nur Konsole.")
        return None


def settings_line(group: str = "segmentation") -> str:
    """Eine Zeile mit allen aktuell wirksamen Werten einer Einstellungs-Gruppe
    (Werksstand oder eigener Wert) — damit im Log später nachvollziehbar ist,
    mit welchen Parametern ein Lauf entstanden ist."""
    from modules import settings
    items = []
    defaults = settings.get_defaults()
    for name, spec in settings.SETTINGS_SPEC.items():
        if spec[4] != group:
            continue
        val = settings.get(name)
        mark = "" if val == defaults[name] else "*"
        items.append(f"{name}={val}{mark}")
    return f"[settings] {group} ('*' = eigener Wert): " + ", ".join(items)
