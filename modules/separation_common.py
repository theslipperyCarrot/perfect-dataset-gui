"""
Gemeinsame Logik für alle Vocal-Separation-Engines (Demucs, UVR/audio-separator).

Beide Engines liefern am Ende dasselbe Zwischenergebnis: eine Vocals-Spur und
eine "Rest"-Spur (Musik/Instrumente/Rauschen). Alles, was NACH dieser
Trennung passiert — Stille-Sicherheitscheck, optionales Herausschneiden von
musik-dominierten Abschnitten, optionales DeepFilterNet-Denoising, finales
Speichern — ist Engine-unabhängig und lebt deshalb hier statt doppelt in
demucs_separation.py und uvr_separation.py.
"""
import sys
import time
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import soundfile as sf
import librosa

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import PROCESSED_DIR, WORKING_SAMPLE_RATE
from modules import settings

# Rückmeldung während Tab 2 (0.26.2): jede Stufe schreibt eine Zeile ins Log und
# meldet sich optional bei der GUI (Fortschrittsbalken-Text). Vorher war bei
# längeren Dateien über Minuten nichts zu sehen.
_stage_cb = None
_stage_t0 = {}


def set_stage_callback(cb):
    """cb(dateiname, meldung) oder None."""
    global _stage_cb
    _stage_cb = cb


def log_stage(name: str, msg: str, start: bool = False):
    """Eine Statuszeile `[tab2] <Datei>: <Meldung> (+X s seit Dateistart)`."""
    now = time.time()
    if start or name not in _stage_t0:
        _stage_t0[name] = now
    print(f"[tab2] {name}: {msg} (+{now - _stage_t0[name]:.0f} s)", flush=True)
    if _stage_cb:
        try:
            _stage_cb(name, msg)
        except Exception:
            pass


SILENCE_RMS_THRESHOLD = 1e-4  # ~ -80 dBFS; deutlich unter jeder normalen Sprachaufnahme


@dataclass
class DemucsResult:
    """Name aus Kompatibilitätsgründen (v0.7-0.17 hieß die Engine nur
    "Demucs") beibehalten — wird von beiden Engines genutzt."""
    source_path: str
    target_path: str
    success: bool
    message: str = ""
    info: str = ""  # zusätzliche Erfolgs-Info (z.B. "12% wegen Musik herausgeschnitten")


def _rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0


def find_active_regions(
    mono_audio: np.ndarray, sr: int,
    window_s: float = None,
    min_silence_s: float = None,
    rms_threshold: float = None,
) -> list:
    """Liefert eine Liste von (start_sample, end_sample)-Regionen, die NICHT
    aus längerer, echter Stille bestehen — nur diese müssen durch die teure
    Trennung (Demucs/UVR). Bewusst KEIN Sprach-/Musik-Unterschied (das würde
    VAD brauchen, und VAD ist ausgerechnet bei lauter Hintergrundmusik
    unzuverlässig — genau dort, wo die Trennung am nötigsten ist). Stattdessen
    ein simpler Pegel-Check: alles, was klar über dem Rauschboden liegt
    (Sprache UND Musik gleichermaßen), zählt als "aktiv".

    window_s/min_silence_s/rms_threshold: None -> aktuelle Einstellung aus
    dem Einstellungen-Tab (settings.py) wird zur Laufzeit geholt. Explizite
    Werte (z.B. für Tests) übersteuern das.

    Kurze Pausen (< min_silence_s) werden bewusst NICHT herausgetrennt, um
    normale Sprechpausen zwischen Sätzen nicht aus dem Zusammenhang zu
    reißen — nur längere Stille-Strecken (Intro, Outro, lange Pausen)
    werden übersprungen.

    Bei einer Datei, die laut Schwelle KOMPLETT still wäre, wird sicherheits-
    halber die gesamte Datei als eine aktive Region zurückgegeben — lieber
    einmal unnötig trennen, als eine falsch als "still" erkannte Datei
    komplett zu überspringen."""
    if window_s is None:
        window_s = settings.get("SILENCE_SKIP_WINDOW_S")
    if min_silence_s is None:
        min_silence_s = settings.get("SILENCE_SKIP_MIN_DURATION_S")
    if rms_threshold is None:
        rms_threshold = settings.get("SILENCE_SKIP_RMS_THRESHOLD")

    window = max(1, int(window_s * sr))
    n = len(mono_audio)
    if n == 0:
        return []

    is_silent = [
        _rms(mono_audio[start:min(n, start + window)]) < rms_threshold
        for start in range(0, n, window)
    ]

    min_windows = max(1, int(round(min_silence_s / window_s)))
    active_mask = [True] * len(is_silent)
    i = 0
    while i < len(is_silent):
        if is_silent[i]:
            j = i
            while j < len(is_silent) and is_silent[j]:
                j += 1
            if (j - i) >= min_windows:
                for k in range(i, j):
                    active_mask[k] = False
            i = j
        else:
            i += 1

    regions = []
    i = 0
    while i < len(active_mask):
        if active_mask[i]:
            j = i
            while j < len(active_mask) and active_mask[j]:
                j += 1
            regions.append((i * window, min(n, j * window)))
            i = j
        else:
            i += 1

    return regions if regions else [(0, n)]


def build_active_only_buffer(audio: np.ndarray, regions: list) -> np.ndarray:
    """Baut einen zusammenhängenden Puffer NUR aus den aktiven Regionen, für
    einen einzigen, zusammenhängenden Trennungs-Durchlauf statt vieler
    kleiner Aufrufe. `audio` kann mono (1D) oder mehrkanalig (Kanäle zuerst,
    z.B. Demucs-Tensor-Layout) sein — Slicing erfolgt auf der letzten Achse."""
    if not regions:
        return audio[..., :0]
    return np.concatenate([audio[..., s:e] for s, e in regions], axis=-1)


def reassemble_from_active(
    full_length: int, regions: list, active_result: np.ndarray, silent_source: np.ndarray,
    sr: int, crossfade_s: float = None,
) -> np.ndarray:
    """Baut die Original-Zeitachse aus dem getrennten Ergebnis (nur für die
    aktiven Regionen vorhanden) und `silent_source` (unverändertes Original
    für die übersprungenen Stille-Abschnitte) wieder zusammen. Mit kurzem
    Crossfade an jedem Übergang, damit an den Nahtstellen kein hörbarer
    Klick entsteht. Längenabweichungen (z.B. durch Rundung beim Resampling
    zwischen Client- und Server-Samplerate) werden defensiv mit Stille
    aufgefüllt/abgeschnitten statt einen Fehler zu werfen.

    crossfade_s: None -> aktuelle Einstellung aus dem Einstellungen-Tab."""
    if crossfade_s is None:
        crossfade_s = settings.get("SILENCE_SKIP_CROSSFADE_S")
    out = np.zeros(full_length, dtype=np.float32)
    active_result = np.asarray(active_result, dtype=np.float32)
    silent_source = np.asarray(silent_source, dtype=np.float32)
    fade_len = max(1, int(crossfade_s * sr))

    def _safe_slice(src: np.ndarray, start: int, end: int) -> np.ndarray:
        start = max(0, min(start, len(src)))
        end = max(start, min(end, len(src)))
        chunk = src[start:end]
        want = end - start
        if len(chunk) < want:
            chunk = np.pad(chunk, (0, want - len(chunk)))
        return chunk

    pos = 0  # Position im active_result-Puffer
    prev_end = 0
    for start, end in regions:
        start = min(start, full_length)
        end = min(end, full_length)
        if start > prev_end:
            out[prev_end:start] = _safe_slice(silent_source, prev_end, start)

        length = end - start
        chunk = active_result[pos:pos + length]
        if len(chunk) < length:
            chunk = np.pad(chunk, (0, length - len(chunk)))
        out[start:end] = chunk
        pos += length

        # Crossfade am Übergang Stille -> aktiv (nur wenn davor tatsächlich
        # eine übersprungene Stille-Region lag, nicht am allerersten Sample)
        if start > 0 and start > prev_end - 1:
            f = min(fade_len, start, length)
            if f > 0:
                fade_in = np.linspace(0.0, 1.0, f)
                out[start:start + f] = (
                    out[start:start + f] * fade_in + _safe_slice(silent_source, start, start + f) * (1 - fade_in)
                )
        prev_end = end

    if prev_end < full_length:
        out[prev_end:full_length] = _safe_slice(silent_source, prev_end, full_length)
        # Crossfade am Übergang aktiv -> Stille
        f = min(fade_len, full_length - prev_end, prev_end)
        if f > 0:
            fade_out = np.linspace(1.0, 0.0, f)
            out[prev_end - f:prev_end] = (
                out[prev_end - f:prev_end] * fade_out
                + _safe_slice(silent_source, prev_end - f, prev_end) * (1 - fade_out)
            )

    return out



def finalize_vocals(
    raw_path: Path, vocals_audio: np.ndarray, other_audio: np.ndarray, sr: int,
    target_sr: int = WORKING_SAMPLE_RATE, denoise: bool = True,
    music_mode: str = "remove_music", pre_info: str = "", breath: bool = None, pausefill: bool = None,
) -> DemucsResult:
    """Gemeinsamer Rest der Pipeline nach der reinen Trennung: Stille-Sicherheits-
    checks, optionales Denoising, Resampling, Pausen säubern (Musikreste durch
    Raumton ersetzen), Atemzüge, Musik-Erkennung (nur Log/Info) und finales
    Speichern nach PROCESSED_DIR. `other_audio` ist die
    Summe aller Nicht-Vocals-Stems (bei Demucs: drums+bass+other, bei UVR:
    die eine "Instrumental"-Spur). `pre_info` wird der Info-Meldung
    vorangestellt (z.B. wie viel Prozent der Datei als Stille übersprungen
    wurde, siehe find_active_regions())."""
    info = pre_info

    # Musik-Messung (0.31.3): solange die Stems da sind, Pegel beider Spuren je Fenster
    # speichern — danach ist nicht mehr feststellbar, wo im Original Musik war. Die
    # Entscheidung (♪ in Tab 4, Verwerfen im Schneide-Modus) fällt erst später in Tab 3/4.
    from modules import music_detect
    music_meas = None
    cut_mode = music_mode == "cut_music_sections"
    if music_detect.has_stems(other_audio):
        music_meas = music_detect.measure_stems(vocals_audio, other_audio, sr)
        music_detect.describe(raw_path.name, music_meas, "cut" if cut_mode else "remove")
    elif cut_mode:
        print(f"[music] {raw_path.name}: WARNUNG — keine Trennung gelaufen, Musik kann nicht gemessen werden", flush=True)
        cut_mode = False
    if cut_mode:
        # Modus "Musik herausschneiden": das ORIGINAL (ungetrennt) wird verwendet.
        orig, orig_sr = sf.read(str(raw_path))
        if orig.ndim > 1:
            orig = orig.mean(axis=1)
        vocals_audio, sr = np.asarray(orig, dtype=np.float32), orig_sr
        if info:
            info += "; "
        info += "Original ohne Trennung (Clips mit Musik werden in Tab 3 verworfen)"

    rms_after_separation = _rms(vocals_audio)
    if rms_after_separation < SILENCE_RMS_THRESHOLD:
        return DemucsResult(
            str(raw_path), "", False,
            f"Ergebnis nach der Trennung ist verdächtig leise/leer (RMS={rms_after_separation:.2e}) — "
            "vermutlich ein Fehler in der Verarbeitung statt eines echten Ergebnisses, "
            "kein 'Erfolg' zum Sicherheitscheck. Bitte Ausgangsdatei/Terminal-Log prüfen.",
        )

    if denoise:
        log_stage(raw_path.name, "Denoise (DeepFilterNet) läuft ...")
        from modules.denoise import denoise_file
        DEMUCS_TMP_DIR = PROCESSED_DIR / "_demucs_tmp"
        DEMUCS_TMP_DIR.mkdir(parents=True, exist_ok=True)
        tmp_in = DEMUCS_TMP_DIR / f"{raw_path.stem}_vocals.wav"
        sf.write(str(tmp_in), vocals_audio, sr, subtype="PCM_16")

        denoised_path = DEMUCS_TMP_DIR / f"{raw_path.stem}_denoised.wav"
        denoise_file(tmp_in, denoised_path)
        vocals_audio, sr = sf.read(str(denoised_path))
        log_stage(raw_path.name, "Denoise fertig")

        rms_after_denoise = _rms(np.asarray(vocals_audio))
        if rms_after_denoise < SILENCE_RMS_THRESHOLD:
            return DemucsResult(
                str(raw_path), "", False,
                f"Ergebnis nach DeepFilterNet-Denoising ist verdächtig leise/leer "
                f"(RMS={rms_after_denoise:.2e}) — die Trennung war noch ok, das "
                "Denoising hat das Signal aber offenbar komplett weggefiltert.",
            )

    if sr != target_sr:
        vocals_audio = librosa.resample(
            np.asarray(vocals_audio, dtype=np.float32), orig_sr=sr, target_sr=target_sr,
        )

    # Pausen säubern (seit 0.31.0): Musikreste in Sprechpausen (typisch 20-30 dB
    # unter der Sprache) durch sauberen Raumton aus derselben Aufnahme ersetzen.
    if pausefill is not False:
        from modules import pause_fill
        vocals_audio = np.asarray(vocals_audio, dtype=np.float32)
        vocals_audio, n_pf, pf_s, pf_info = pause_fill.fill_pauses(vocals_audio, target_sr)
        lvl = pf_info.get("level_db")
        if n_pf:
            print(f"[pausefill] {raw_path.name}: {n_pf} Pause(n) ({pf_s:.1f}s) durch Raumton ersetzt; "
                  f"Sprechpegel {lvl:.0f} dB, Raumton {pf_info['tone_db']:.0f} dB", flush=True)
            if info:
                info += "; "
            info += f"{n_pf} Pausen ({pf_s:.0f}s) mit Raumton gesäubert"
        else:
            print(f"[pausefill] {raw_path.name}: nichts ersetzt ({pf_info.get('reason') or 'keine Pause betroffen'})", flush=True)

    # Optional (BREATH_REDUCE_DB > 0): Atemzüge erkennen (Respiro-en) und leise
    # ziehen / durch Raumton ersetzen — NACH dem Resampling, auf dem Endformat.
    atten_db = settings.get("BREATH_REDUCE_DB")
    if breath is True and atten_db <= 0:
        atten_db = 20.0  # in Tab 2 ausdrücklich angehakt, Einstellung steht auf 0 -> Richtwert
    elif breath is False:
        atten_db = 0.0
    if atten_db > 0:
        from modules import breath_detect
        from modules.breath_reduce import reduce_breaths
        log_stage(raw_path.name, "Atemerkennung (Respiro-en) läuft ...")
        vocals_audio = np.asarray(vocals_audio, dtype=np.float32)
        breaths = breath_detect.detect_safe(vocals_audio, target_sr)
        vocals_audio, n_br, br_s, mode = reduce_breaths(
            vocals_audio, target_sr, atten_db, breaths, room_tone=bool(settings.get("BREATH_ROOMTONE")),
        )
        listing = ", ".join(f"{a:.1f}-{b:.1f}" for a, b in breaths[:60])
        print(f"[breath] {raw_path.name}: {len(breaths)} Atemzug/-züge erkannt ({br_s:.1f}s), Modus {mode}"
              f"{'' if not listing else ': ' + listing}{' …' if len(breaths) > 60 else ''}", flush=True)
        if info:
            info += "; "
        info += (f"{n_br} Atemzüge ({br_s:.0f}s) durch Raumton ersetzt" if mode == "Raumton"
                 else f"{n_br} Atemzüge ({br_s:.0f}s) um {atten_db:.0f} dB abgesenkt")

    target_path = PROCESSED_DIR / f"{raw_path.stem}.wav"
    sf.write(str(target_path), vocals_audio, target_sr, subtype="PCM_16")
    try:
        if music_meas is not None:
            music_detect.save_measure(raw_path.stem, music_meas, "cut" if cut_mode else "remove")
        else:
            music_detect.clear_measure(raw_path.stem)
    except Exception as e:
        print(f"[music] {raw_path.name}: Messung nicht gespeichert ({type(e).__name__}: {e})", flush=True)
    log_stage(raw_path.name, "fertig gespeichert")

    return DemucsResult(str(raw_path), str(target_path), True, info=info)


def passthrough_audio(raw_path: Path) -> tuple:
    """Ohne Trennung (Schritt in Tab 2 abgewählt): Rohdatei unverändert als
    "Vocals" weiterreichen (Tab 1 hat sie schon auf Mono/Arbeits-Samplerate
    gebracht). Gibt (vocals, other, sr, skip_fraction) wie _separate_all zurück."""
    audio, sr = sf.read(str(raw_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = np.asarray(audio, dtype=np.float32)
    return audio, np.zeros_like(audio), sr, 0.0


def truncate_output(text: str, head: int = 800, tail: int = 1200) -> str:
    """Behält Anfang UND Ende einer langen Fehlerausgabe, statt nur das Ende —
    wichtige frühe Meldungen (z.B. fehlende Abhängigkeiten) gehen sonst verloren."""
    if len(text) <= head + tail:
        return text
    return f"{text[:head]}\n[... gekürzt ...]\n{text[-tail:]}"


def list_processed_files() -> list:
    return sorted(PROCESSED_DIR.glob("*.wav"))
