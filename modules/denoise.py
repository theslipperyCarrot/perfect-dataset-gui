"""
Optionales Denoising mit DeepFilterNet.

Demucs trennt Musik/Instrumente von Sprache, entfernt aber kein
Mikro-Hiss, Raumhall oder Lüfter-/Grundrauschen in der Sprachspur
selbst. DeepFilterNet ist ein leichtgewichtiges, echtzeitfähiges
Modell genau dafür.

Läuft als SEPARATER Server (denoise_server/, eigene venv) — DeepFilterNet
(max. Version 0.5.6) braucht zwingend numpy<2.0, was mit modernen
whisperx/ctranslate2-Versionen (numpy>=2.0) im Hauptprojekt nicht in
derselben Umgebung koexistieren kann. Client hier ruft den Server nur
per HTTP auf, mit Fallback (Original unverändert zurückgeben), falls der
Server mal nicht erreichbar ist — bricht die Pipeline dadurch nicht ab.
"""
import sys
from pathlib import Path

import requests

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DENOISE_SERVER_URL, SEPARATOR_SERVER_URL


def free_gpu_servers() -> None:
    """Bittet Denoise- und Separator-Server, ihren GPU-Speicher freizugeben
    (0.28.3). Fehler werden ignoriert (Server evtl. nicht gestartet)."""
    for url in (DENOISE_SERVER_URL, SEPARATOR_SERVER_URL):
        try:
            base = url.rsplit("/", 1)[0]
            r = requests.post(base + "/free", timeout=20)
            if r.ok and r.json().get("reserved_mib_before"):
                print(f"[gpu] {base}: {r.json()['reserved_mib_before']} MiB freigegeben", flush=True)
        except Exception:
            pass


def denoise_file(input_path: Path, output_path: Path, timeout: float = 120.0) -> Path:
    """Entfernt Restrauschen aus input_path und schreibt nach output_path.
    Bei nicht erreichbarem Denoise-Server wird die Eingabedatei unverändert
    nach output_path kopiert (Pipeline läuft weiter, nur ohne Denoising)."""
    # Timeout wächst mit der Audiolänge (0.24.1) — ein fester Wert würde bei
    # langen Aufnahmen abbrechen und still auf das unbearbeitete Audio
    # zurückfallen.
    try:
        import soundfile as sf
        duration_s = float(sf.info(str(input_path)).duration)
    except Exception:
        duration_s = 0.0
    timeout = max(timeout, 2.0 * duration_s + 60.0)
    last_err = None
    for attempt in (1, 2):
        try:
            with open(input_path, "rb") as fh:
                resp = requests.post(DENOISE_SERVER_URL, files={"file": fh}, timeout=timeout)
            resp.raise_for_status()
            with open(output_path, "wb") as out:
                out.write(resp.content)
            return output_path
        except Exception as e:
            last_err = e
            detail = ""
            try:
                detail = f" — Server: {e.response.json().get('detail', '')}"  # type: ignore[attr-defined]
            except Exception:
                pass
            print(f"[denoise] Versuch {attempt}/2 fehlgeschlagen für {input_path.name}: {e}{detail}", flush=True)
            if attempt == 1:
                free_gpu_servers()
    print(f"[denoise] Denoise-Server nicht erreichbar/Fehler ({last_err}) — "
          f"nutze unbearbeitetes Audio für {input_path.name}.", flush=True)
    import shutil
    shutil.copy(input_path, output_path)
    return output_path
