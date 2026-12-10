"""
Läufe (seit 0.26.2): jeder Arbeitsdurchgang bekommt einen eigenen Ordner

    data/runs/<JJJJ-MM-TT_HHMMSS>/{raw, processed, segments, export}

und `data/current` ist ein (relativer) Symlink auf den aktiven Lauf. Die Pfade
in config.py (RAW_DIR usw.) zeigen auf data/current/..., müssen also nirgends
geändert werden — auch die Worker-Subprozesse (Tab 3, Round-Trip, Neu-
Zuschnitt) landen automatisch im aktiven Lauf. Ein Wechsel des Laufs ist nur
ein Umhängen des Symlinks (atomar).

Dieses Modul hängt bewusst an nichts anderem (nur pathlib), damit config.py
es beim Import benutzen kann.
"""
import os
import shutil
from datetime import datetime
from pathlib import Path

SUBDIRS = ("raw", "processed", "segments", "export")


def runs_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "runs"


def current_link(data_dir: Path) -> Path:
    return Path(data_dir) / "current"


def _new_name(data_dir: Path, suffix: str = "") -> str:
    base = datetime.now().strftime("%Y-%m-%d_%H%M%S") + suffix
    name, n = base, 1
    while (runs_dir(data_dir) / name).exists():
        n += 1
        name = f"{base}-{n}"
    return name


def _make_run_dirs(run_path: Path):
    for sub in SUBDIRS:
        (run_path / sub).mkdir(parents=True, exist_ok=True)


def _point_to(data_dir: Path, name: str):
    """Symlink data/current -> runs/<name> atomar umhängen (relativ)."""
    link = current_link(data_dir)
    tmp = Path(data_dir) / f".current_tmp_{os.getpid()}"
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    os.symlink(os.path.join("runs", name), tmp)
    os.replace(tmp, link)


def ensure_current(data_dir: Path) -> Path:
    """Stellt sicher, dass es einen aktiven Lauf gibt (legt beim allerersten
    Start einen an und übernimmt dabei den alten Aufbau data/raw usw.)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    runs_dir(data_dir).mkdir(exist_ok=True)
    link = current_link(data_dir)
    if link.is_symlink() and link.exists():
        _make_run_dirs(link)  # fehlende Unterordner ergänzen
        return link
    if link.exists() and not link.is_symlink():
        raise RuntimeError(f"{link} existiert, ist aber kein Symlink — bitte umbenennen/entfernen.")
    # alter Aufbau (vor 0.26.2): data/raw, data/processed, ... -> als eigener Lauf übernehmen
    legacy = [data_dir / s for s in SUBDIRS if (data_dir / s).is_dir() and not (data_dir / s).is_symlink()]
    if link.is_symlink():  # kaputter Link (Lauf gelöscht)
        link.unlink()
    name = _new_name(data_dir, "_vorher" if legacy else "")
    run_path = runs_dir(data_dir) / name
    run_path.mkdir(parents=True)
    for d in legacy:
        shutil.move(str(d), str(run_path / d.name))
    _make_run_dirs(run_path)
    _point_to(data_dir, name)
    return link


def current_name(data_dir: Path) -> str:
    link = current_link(data_dir)
    return os.path.basename(os.readlink(link)) if link.is_symlink() else ""


def list_runs(data_dir: Path) -> list:
    """Alle Läufe, neueste zuerst."""
    d = runs_dir(data_dir)
    if not d.exists():
        return []
    return sorted((p.name for p in d.iterdir() if p.is_dir()), reverse=True)


def run_has_content(run_path: Path) -> bool:
    for sub in SUBDIRS:
        d = Path(run_path) / sub
        if d.is_dir() and any(f.is_file() for f in d.rglob("*")):
            return True
    return False


def _run_size_mb(run_path: Path) -> float:
    return sum(f.stat().st_size for f in Path(run_path).rglob("*") if f.is_file()) / 1e6


def describe_runs(data_dir: Path) -> list:
    """Anzeige-Texte für ein Dropdown: (Beschriftung, Name)."""
    cur = current_name(data_dir)
    out = []
    for n in list_runs(data_dir):
        rp = runs_dir(data_dir) / n
        label = f"{n}  ({_run_size_mb(rp):.0f} MB{', leer' if not run_has_content(rp) else ''})"
        if n == cur:
            label += "  ← aktiv"
        out.append((label, n))
    return out


def new_run(data_dir: Path, keep_old: int = None) -> str:
    """Legt einen neuen, leeren Lauf an und macht ihn aktiv. Ein bisher aktiver
    LEERER Lauf wird dabei gelöscht (kein Ordner-Müll durch Mehrfach-Resets).
    keep_old: danach so viele ÄLTERE Läufe behalten (None = nicht aufräumen).
    Rückgabe: Name des neuen Laufs."""
    data_dir = Path(data_dir)
    ensure_current(data_dir)
    old = current_name(data_dir)
    name = _new_name(data_dir)
    _make_run_dirs(runs_dir(data_dir) / name)
    _point_to(data_dir, name)
    if old and not run_has_content(runs_dir(data_dir) / old):
        shutil.rmtree(runs_dir(data_dir) / old, ignore_errors=True)
    if keep_old is not None:
        prune(data_dir, keep_old)
    return name


def prune(data_dir: Path, keep_old: int) -> list:
    """Löscht die ältesten Läufe, sodass außer dem aktiven höchstens `keep_old`
    weitere übrig bleiben. Gibt die gelöschten Namen zurück."""
    cur = current_name(data_dir)
    others = [n for n in list_runs(data_dir) if n != cur]  # neueste zuerst
    removed = []
    for n in others[max(0, int(keep_old)):]:
        shutil.rmtree(runs_dir(data_dir) / n, ignore_errors=True)
        removed.append(n)
    return removed


def switch_run(data_dir: Path, name: str) -> str:
    if name not in list_runs(data_dir):
        raise FileNotFoundError(f"Lauf '{name}' existiert nicht.")
    _make_run_dirs(runs_dir(data_dir) / name)
    _point_to(data_dir, name)
    return name


def delete_run(data_dir: Path, name: str) -> str:
    if name == current_name(data_dir):
        raise ValueError("Der aktive Lauf kann nicht gelöscht werden (erst Reset oder Lauf wechseln).")
    shutil.rmtree(runs_dir(data_dir) / name, ignore_errors=True)
    return name
