"""
Laufzeit-Einstellungen für Workflow-Parameter, die im GUI-Tab "Einstellungen"
verändert werden können, ohne den Code anzufassen.

Prinzip: config.py bleibt die Quelle der WERKSEINSTELLUNGEN (Defaults) —
unverändert. Dieses Modul verwaltet zusätzlich lokale Überschreibungen, die
in settings.json (Projekt-Wurzelverzeichnis, NICHT in data/ — überlebt also
auch einen Reset) gespeichert werden. Module, die einen der hier gelisteten
Parameter benutzen, rufen settings.get("NAME") zur Laufzeit auf, statt die
config.py-Konstante direkt und fest zu importieren — eine Änderung im
Einstellungen-Tab wirkt dadurch sofort beim nächsten Durchlauf, ganz ohne
GUI-Neustart.

Bewusst nur die Parameter hier, die den WORKFLOW/das Ergebnis beeinflussen
(Clip-Länge, Schwellwerte, Trim/Padding, Lautstärke-Ziel...). Rein
technisches (Server-Ports/-URLs, Pfade, Samplerate, Modell-Dateinamen)
bleibt ausschließlich in config.py — ein Ändern davon zur Laufzeit wäre
riskant (z.B. Samplerate mitten im Projekt) oder braucht ohnehin einen
Neustart (Server-Ports).
"""
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

SETTINGS_PATH = config.BASE_DIR / "settings.json"

# name -> (Werkseinstellung aus config.py, min, max, step, Gruppe, Nachkomma-
# stellen für die Anzeige). Gruppe steuert nur, in welchem Abschnitt des
# Einstellungen-Tabs ein Parameter erscheint (siehe app.py) — keine
# funktionale Bedeutung hier.
SETTINGS_SPEC = {
    # --- Segmentierung (Tab 3) ---
    "MIN_CLIP_DURATION_S": (config.MIN_CLIP_DURATION_S, 0.5, 10.0, 0.1, "segmentation", 1),
    "MAX_CLIP_DURATION_S": (config.MAX_CLIP_DURATION_S, 2.0, 20.0, 0.5, "segmentation", 1),
    "MIN_SILENCE_GAP_S": (config.MIN_SILENCE_GAP_S, 0.05, 2.0, 0.05, "segmentation", 2),
    "SILERO_VAD_THRESHOLD": (config.SILERO_VAD_THRESHOLD, 0.1, 0.9, 0.05, "segmentation", 2),
    "WORD_BOUNDARY_PAD_S": (config.WORD_BOUNDARY_PAD_S, 0.0, 0.5, 0.01, "segmentation", 2),
    "ENERGY_SNAP_RADIUS_S": (config.ENERGY_SNAP_RADIUS_S, 0.0, 0.5, 0.01, "segmentation", 2),
    "BOUNDARY_EXTEND_MAX_S": (config.BOUNDARY_EXTEND_MAX_S, 0.0, 0.5, 0.01, "segmentation", 2),
    "COMMA_SPLIT_MIN_GAP_S": (config.COMMA_SPLIT_MIN_GAP_S, 0.0, 1.0, 0.05, "segmentation", 2),
    "JUNCTION_START_LEAD_S": (config.JUNCTION_START_LEAD_S, 0.0, 0.3, 0.01, "segmentation", 2),
    "PAUSE_MIN_S": (config.PAUSE_MIN_S, 0.03, 0.5, 0.01, "segmentation", 2),
    "START_EXTEND_MAX_S": (config.START_EXTEND_MAX_S, 0.0, 1.0, 0.05, "segmentation", 2),
    "SILENCE_TRIM_TOP_DB": (config.SILENCE_TRIM_TOP_DB, 10, 60, 1, "segmentation", 0),
    "SILENCE_TRIM_MAX_S": (config.SILENCE_TRIM_MAX_S, 0.0, 0.5, 0.01, "segmentation", 2),
    "FADE_DURATION_S": (config.FADE_DURATION_S, 0.0, 0.5, 0.01, "segmentation", 2),
    "WHISPERX_BATCH_SIZE": (config.WHISPERX_BATCH_SIZE, 1, 32, 1, "segmentation", 0),
    "RECLIP_MARGIN_S": (config.RECLIP_MARGIN_S, 0.5, 5.0, 0.5, "segmentation", 1),
    "RECLIP_MAX_ATTEMPTS": (config.RECLIP_MAX_ATTEMPTS, 1, 5, 1, "segmentation", 0),
    # --- Music/Noise Removal (Tab 2) ---
    "MUSIC_MARK_ABS_DB": (config.MUSIC_MARK_ABS_DB, 10.0, 60.0, 1.0, "music", 0),
    "MUSIC_MARK_FLOOR_DB": (config.MUSIC_MARK_FLOOR_DB, 3.0, 40.0, 1.0, "music", 0),
    "MUSIC_MARK_MIN_FRAC": (config.MUSIC_MARK_MIN_FRAC, 0.01, 1.0, 0.01, "music", 2),
    "PAUSEFILL_REL_DB": (config.PAUSEFILL_REL_DB, 10.0, 40.0, 1.0, "music", 0),
    "PAUSEFILL_CLEAN_DB": (config.PAUSEFILL_CLEAN_DB, 15.0, 60.0, 1.0, "music", 0),
    "PAUSEFILL_MIN_PAUSE_S": (config.PAUSEFILL_MIN_PAUSE_S, 0.1, 2.0, 0.05, "music", 2),
    "PAUSEFILL_MARGIN_S": (config.PAUSEFILL_MARGIN_S, 0.0, 0.3, 0.01, "music", 2),
    "SILENCE_SKIP_WINDOW_S": (config.SILENCE_SKIP_WINDOW_S, 0.1, 2.0, 0.1, "music", 1),
    "SILENCE_SKIP_MIN_DURATION_S": (config.SILENCE_SKIP_MIN_DURATION_S, 0.5, 10.0, 0.5, "music", 1),
    "SILENCE_SKIP_RMS_THRESHOLD": (config.SILENCE_SKIP_RMS_THRESHOLD, 0.0001, 0.02, 0.0005, "music", 4),
    "SILENCE_SKIP_CROSSFADE_S": (config.SILENCE_SKIP_CROSSFADE_S, 0.0, 0.3, 0.01, "music", 2),
    "BREATH_REDUCE_DB": (config.BREATH_REDUCE_DB, 0.0, 40.0, 1.0, "music", 0),
    "BREATH_ROOMTONE": (config.BREATH_ROOMTONE, 0, 1, 1, "music", 0),
    "BREATH_DETECT_THRESHOLD": (config.BREATH_DETECT_THRESHOLD, 0.05, 1.0, 0.05, "music", 2),
    "BREATH_MIN_S": (config.BREATH_MIN_S, 0.05, 0.6, 0.01, "music", 2),
    # --- Sprecher-Auswahl (Tab 2b) ---
    "SPEAKER_WINDOW_S": (config.SPEAKER_WINDOW_S, 0.8, 4.0, 0.1, "speaker", 1),
    "SPEAKER_HOP_S": (config.SPEAKER_HOP_S, 0.1, 2.0, 0.05, "speaker", 2),
    "SPEAKER_CLUSTER_DIST": (config.SPEAKER_CLUSTER_DIST, 0.2, 0.9, 0.05, "speaker", 2),
    "SPEAKER_TARGET_MIN_SIM": (config.SPEAKER_TARGET_MIN_SIM, 0.2, 0.95, 0.05, "speaker", 2),
    "SPEAKER_WINDOW_MIN_SIM": (config.SPEAKER_WINDOW_MIN_SIM, 0.0, 0.8, 0.05, "speaker", 2),
    "SPEAKER_AUTO_APPLY": (config.SPEAKER_AUTO_APPLY, 0, 1, 1, "speaker", 0),
    "SPEAKER_WINDOW_SELF": (config.SPEAKER_WINDOW_SELF, 0, 1, 1, "speaker", 0),
    "CLIPCHECK_ENABLED": (config.CLIPCHECK_ENABLED, 0, 1, 1, "speaker", 0),
    "CLIPCHECK_TRIM": (config.CLIPCHECK_TRIM, 0, 1, 1, "speaker", 0),
    "CLIPCHECK_EMBED": (config.CLIPCHECK_EMBED, 0, 1, 1, "speaker", 0),
    "CLIPPITCH_ENABLED": (config.CLIPPITCH_ENABLED, 0, 1, 1, "speaker", 0),
    "CLIPPITCH_SEMITONES": (config.CLIPPITCH_SEMITONES, 3.0, 20.0, 0.5, "speaker", 1),
    "CLIPPITCH_UP_SEMITONES": (config.CLIPPITCH_UP_SEMITONES, 3.0, 24.0, 0.5, "speaker", 1),
    "CLIPPITCH_MIN_REL_DB": (config.CLIPPITCH_MIN_REL_DB, -60.0, 0.0, 1.0, "speaker", 0),
    "CLIPPITCH_MIN_S": (config.CLIPPITCH_MIN_S, 0.1, 1.0, 0.05, "speaker", 2),
    "CLIPPITCH_EDGE_S": (config.CLIPPITCH_EDGE_S, 0.1, 1.0, 0.05, "speaker", 2),
    "CLIPCHECK_WINDOW_S": (config.CLIPCHECK_WINDOW_S, 0.4, 2.0, 0.05, "speaker", 2),
    "CLIPCHECK_HOP_S": (config.CLIPCHECK_HOP_S, 0.05, 1.0, 0.05, "speaker", 2),
    "CLIPCHECK_MIN_SIM": (config.CLIPCHECK_MIN_SIM, 0.0, 0.8, 0.05, "speaker", 2),
    "CLIPCHECK_MIN_SPEECH": (config.CLIPCHECK_MIN_SPEECH, 0.1, 1.0, 0.05, "speaker", 2),
    "CLIPCHECK_MAX_TRIM_S": (config.CLIPCHECK_MAX_TRIM_S, 0.2, 10.0, 0.1, "speaker", 1),
    "CLIPCHECK_MIN_KEEP_S": (config.CLIPCHECK_MIN_KEEP_S, 0.5, 5.0, 0.1, "speaker", 1),
    # --- Qualitäts-Schwellwerte (Tab 4) ---
    "NISQA_MOS_RED_THRESHOLD": (config.NISQA_MOS_RED_THRESHOLD, 1.0, 5.0, 0.1, "quality", 1),
    "CTC_CHECK_ENABLED": (config.CTC_CHECK_ENABLED, 0, 1, 1, "quality", 0),
    "CTC_EXTRA_SPEECH_REL_DB": (config.CTC_EXTRA_SPEECH_REL_DB, 15.0, 55.0, 1.0, "quality", 0),
    "CTC_ISLAND_PAUSE_MIN_S": (config.CTC_ISLAND_PAUSE_MIN_S, 0.3, 1.5, 0.05, "quality", 2),
    "CTC_ISLAND_MAX_S": (config.CTC_ISLAND_MAX_S, 0.3, 3.0, 0.1, "quality", 1),
    "CTC_EXTRA_CHARS_MIN": (config.CTC_EXTRA_CHARS_MIN, 2, 12, 1, "quality", 0),
    "ASR_CONFIDENCE_RED_THRESHOLD": (config.ASR_CONFIDENCE_RED_THRESHOLD, 0.0, 1.0, 0.05, "quality", 2),
    # --- Läufe (data/runs) ---
    "RUNS_KEEP": (config.RUNS_KEEP, 0, 20, 1, "runs", 0),
    "CLEAN_ON_EXIT": (config.CLEAN_ON_EXIT, 0, 2, 1, "runs", 0),
    # --- Export (Tab 5) ---
    "ONECLICK_GOOD_MIN_SCORE": (config.ONECLICK_GOOD_MIN_SCORE, 0.3, 1.0, 0.05, "export", 2),
    "ONECLICK_MUSIC_TO_REVIEW": (config.ONECLICK_MUSIC_TO_REVIEW, 0, 1, 1, "export", 0),
    "ONECLICK_RECLIP": (config.ONECLICK_RECLIP, 0, 1, 1, "export", 0),
    "XTTS_EVAL_PERCENT": (config.XTTS_EVAL_PERCENT, 1, 50, 1, "export", 0),
    "PERFECT_XTTS_MIN": (config.PERFECT_XTTS_MIN, 0, 1000, 5, "export", 0),
    "PERFECT_RVC_MIN": (config.PERFECT_RVC_MIN, 0, 1000, 5, "export", 0),
    "PRESCREEN_ENABLED": (config.PRESCREEN_ENABLED, 0, 1, 1, "music", 0),
    "PRESCREEN_EDGE_S": (config.PRESCREEN_EDGE_S, 5, 300, 5, "music", 0),
    "PRESCREEN_MAX_PROBE_S": (config.PRESCREEN_MAX_PROBE_S, 60, 3600, 30, "music", 0),
    "PRESCREEN_MIN_DYN_DB": (config.PRESCREEN_MIN_DYN_DB, 5.0, 50.0, 1.0, "music", 0),
    "PRESCREEN_MIN_WINDOWS": (config.PRESCREEN_MIN_WINDOWS, 1, 20, 1, "music", 0),
    "PRESCREEN_FULL_FRAC": (config.PRESCREEN_FULL_FRAC, 0.1, 1.0, 0.05, "music", 2),
    "ONECLICK_EXPORT_MODE": (config.ONECLICK_EXPORT_MODE, 0, 1, 1, "export", 0),
    "TARGET_LUFS": (config.TARGET_LUFS, -36.0, -10.0, 0.5, "export", 1),
}

_overrides: dict = {}


def _load():
    global _overrides
    if SETTINGS_PATH.exists():
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            _overrides = {k: v for k, v in data.items() if k in SETTINGS_SPEC}
        except Exception as e:
            print(f"[settings] settings.json konnte nicht gelesen werden ({e}) — nutze Werkseinstellungen.")
            _overrides = {}
    else:
        _overrides = {}


_load()


def get(name: str):
    """Aktueller Wert: eigene Einstellung falls vorhanden, sonst Werks-
    einstellung aus config.py."""
    if name not in SETTINGS_SPEC:
        raise KeyError(f"Unbekannter Einstellungs-Parameter: {name}")
    return _overrides.get(name, SETTINGS_SPEC[name][0])


def get_all() -> dict:
    return {name: get(name) for name in SETTINGS_SPEC}


def changed() -> dict:
    """Nur die Werte, die von der Werkseinstellung abweichen (für das Protokoll)."""
    return dict(_overrides)


def get_defaults() -> dict:
    return {name: spec[0] for name, spec in SETTINGS_SPEC.items()}


def set_values(values: dict):
    """Setzt mehrere Werte auf einmal und speichert sofort nach settings.json.
    Werte, die exakt der Werkseinstellung entsprechen, werden NICHT als
    Überschreibung gespeichert — hält settings.json klein und macht auf
    einen Blick sichtbar, was tatsächlich verändert wurde."""
    global _overrides
    for name, value in values.items():
        if name not in SETTINGS_SPEC:
            continue
        default = SETTINGS_SPEC[name][0]
        if value == default:
            _overrides.pop(name, None)
        else:
            _overrides[name] = value
    _save()


def reset_all():
    global _overrides
    _overrides = {}
    _save()


def _save():
    with open(SETTINGS_PATH, "w", encoding="utf-8") as fh:
        json.dump(_overrides, fh, ensure_ascii=False, indent=2)
