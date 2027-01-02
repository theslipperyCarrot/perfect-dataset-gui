"""
Zentrale Konfiguration für das Dataset-Prep-Tool.
Alle Module importieren Pfade und Standardwerte von hier, statt sie
hart zu codieren, damit das Tool an eine andere Verzeichnisstruktur
angepasst werden kann, ohne mehrere Dateien anzufassen.

Die hier eingetragenen Werte sind die WERKSEINSTELLUNGEN. Ein Teil davon
(alles, was den Workflow/das Ergebnis beeinflusst — Clip-Länge, Trim/
Padding, Schwellwerte, Lautstärke-Ziel etc.) kann zusätzlich zur Laufzeit
im GUI-Tab "Einstellungen" überschrieben werden, siehe modules/settings.py
und settings.json (Projekt-Wurzelverzeichnis). Diese Datei hier bleibt der
Fallback/die Werkseinstellung — ein Ändern eines Wertes hier setzt also nur
den Default zurück, eine bestehende Überschreibung in settings.json bleibt
davon unberührt. Rein Technisches (Server-Ports/-URLs, Pfade, Samplerate,
Modell-Dateinamen) ist NICHT über die GUI änderbar, nur hier.
"""
from pathlib import Path

# --- Projekt-Version ---
# Semantisch: <1.0.0 solange kein vollständiger Echtdurchlauf (alle 5 Tabs,
# echtes Audio) bestätigt wurde. Wird in Snapshot-Namen mit eingebettet,
# siehe modules/snapshot.py, und im GUI-Header angezeigt.
PROJECT_VERSION = "0.35.3"

# --- Verzeichnisstruktur ---
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# Seit 0.26.2 liegt jeder Arbeitsdurchgang in data/runs/<Datum_Zeit>/; data/current
# ist ein Symlink auf den aktiven Lauf (siehe modules/runs.py). Die Pfade unten
# zeigen auf data/current/..., gelten also automatisch für den aktiven Lauf.
import sys as _sys
if str(BASE_DIR) not in _sys.path:
    _sys.path.append(str(BASE_DIR))
from modules import runs as _runs
_runs.ensure_current(DATA_DIR)
CURRENT_RUN_DIR = DATA_DIR / "current"

RAW_DIR = CURRENT_RUN_DIR / "raw"                # Original-Audio, so wie importiert
PROCESSED_DIR = CURRENT_RUN_DIR / "processed"    # nach Demucs (Musik/Noise entfernt)
SEGMENTS_DIR = CURRENT_RUN_DIR / "segments"      # einzelne Clips nach VAD-Segmentierung
EXPORT_DIR = CURRENT_RUN_DIR / "export"          # (alt, bis 0.28.x) Zwischenablage des Exports
# Seit 0.29.0: fertige Exporte liegen DAUERHAFT in OUTPUT_DIR/<Sprecher>_<Datum>_<Zeit>/
# (bewusst außerhalb von data/, damit Reset/Läufe/Aufräumen sie nie berühren;
# in .gitignore). Die Anwendung löscht dort nie etwas. Pfad hier änderbar.
OUTPUT_DIR = BASE_DIR / "output"

# --- Audio-Standards ---
# Interner Arbeitsstandard, bis feststeht, welche der beiden Ziel-WebUIs
# selbst resampled. 22050 Hz ist der übliche XTTS-v2-Trainingsstandard.
WORKING_SAMPLE_RATE = 22050

EXPORT_SAMPLE_RATES = {
    "xtts": 22050,
    "rvc": 40000,   # RVC-Trainingsstandard; ggf. auf 48000 anpassen je nach RVC-Variante
}

# --- Lautstärke-Normalisierung (beim Export) ---
TARGET_LUFS = -23.0  # Broadcast-/HUI-Audio-Corpus-Standard, einheitlich für konsistentes Training
PEAK_LIMIT = 0.99     # verhindert Clipping nach der Lautstärke-Anhebung

# --- Qualitäts-Scoring (Review-Tab) ---
NISQA_SERVER_URL = "http://localhost:8050/predict"  # separater NISQA-Server, siehe nisqa_server/
DENOISE_SERVER_URL = "http://localhost:8051/denoise"  # separater Denoise-Server, siehe denoise_server/
SEPARATOR_SERVER_URL = "http://localhost:8052/separate"  # separater UVR-Server, siehe separator_server/
# Modell für die UVR-Engine (audio-separator). BS-Roformer gilt aktuell als
# eines der stärksten frei verfügbaren Vocal-Isolation-Modelle. Alternativen
# (z.B. "UVR-MDX-NET-Inst_HQ_3.onnx", "Kim_Vocal_2.onnx") können hier
# eingetragen werden; volle Liste: separator_server/.venv/bin/python -c
# "from audio_separator.separator import Separator; print(Separator().list_supported_model_files())"
SEPARATOR_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
NISQA_MOS_RED_THRESHOLD = 2.5   # NISQA-Skala 1-5: darunter = rot markiert
ASR_CONFIDENCE_RED_THRESHOLD = 0.6  # whisperX-Wortkonfidenz 0-1: darunter = rot markiert

# --- Musik-Markierung je Clip (seit 0.31.3) ---
# Tab 2 misst je Datei den Pegel der Nicht-Sprach-Spur (Musik) der Trenn-Engine; ein Fenster
# (0,5 s) gilt als Musik, wenn sie (a) höchstens ABS_DB unter dem Sprechpegel liegt und
# (b) mindestens FLOOR_DB über ihrem eigenen Ruhe-Boden. Clip = "mit Musik" ab MIN_FRAC seiner
# Fenster. NICHT kalibriert — Logzeilen "[music] ..." und Spalte ♪ in Tab 4 zeigen die Werte.
MUSIC_MARK_ABS_DB = 30.0
MUSIC_MARK_FLOOR_DB = 12.0
MUSIC_MARK_MIN_FRAC = 0.05

# Musikreste in Sprechpausen durch Raumton ersetzen (Tab 2, Schritt "Pausen säubern").
PAUSEFILL_REL_DB = 20.0           # Pause = Pegel unter Sprechpegel - X dB
PAUSEFILL_CLEAN_DB = 30.0         # Pausen unter Sprechpegel - X dB sind schon sauber -> unberührt
PAUSEFILL_MIN_PAUSE_S = 0.25      # kürzere Pausen werden nicht angefasst
PAUSEFILL_MARGIN_S = 0.10         # Rand an beiden Pausenseiten bleibt unverändert (Wortenden)

# --- Stille-Vorprüfung vor Music/Noise Removal (Tab 2) ---
# Läuft VOR der eigentlichen (teuren) Trennung: reine, längere Stille-
# Abschnitte (Intro, Outro, lange Pausen) werden erkannt und NICHT durch
# Demucs/UVR geschickt, sondern unverändert übernommen — spart bei Dateien
# mit viel Leerlauf spürbar Zeit. Bewusst nur ein Pegel-Check (kein VAD):
# VAD ist ausgerechnet bei lauter Hintergrundmusik unzuverlässig, genau dort
# wo die Trennung am nötigsten ist. Siehe modules/separation_common.py,
# find_active_regions().
SILENCE_SKIP_WINDOW_S = 0.5        # Analyse-Fenstergröße für den Pegel-Check
SILENCE_SKIP_MIN_DURATION_S = 2.0  # ab dieser Stille-Länge wird übersprungen (kürzere Pausen bleiben "aktiv")
SILENCE_SKIP_RMS_THRESHOLD = 2e-3  # deutlich unter Sprache/Musik, aber über normalem Rauschboden
SILENCE_SKIP_CROSSFADE_S = 0.03    # Crossfade an jeder Naht zwischen übersprungener Stille und Trennungs-Ergebnis

# --- VAD / Segmentierung ---
# Zielwerte für Clip-Länge (Sekunden) — orientiert an XTTS/RVC-Trainingsempfehlungen
MIN_CLIP_DURATION_S = 2.0
MAX_CLIP_DURATION_S = 11.0   # seit 0.24.2 (vorher 10): XTTS-v2-Training verwirft Clips ab max_wav_length=255995 Samples (~11.6 s bei 22,05 kHz); 11 s + Polster bleibt knapp darunter und gibt dem Schnitt mehr Spielraum
# Mindest-Stille (Sekunden) zwischen zwei Segmenten, um Atmer/Breath-Reste
# nicht als eigenes Clip-Ende zu werten
MIN_SILENCE_GAP_S = 0.3

SILERO_VAD_THRESHOLD = 0.5  # Sprach-Wahrscheinlichkeit, ab der als Sprache gewertet wird

# whisperX-Wortausrichtung ist am Rand nicht perfekt (Wortanfang/-ende kann
# um zehn bis hundert Millisekunden daneben liegen). Seit 0.24.0 werden die
# Schnittzeiten deshalb anhand des Audiosignals bestimmt, siehe
# _place_boundaries() in modules/segment_and_transcribe.py:
#  * Grenzen Wörter zweier Clips (fast) direkt aneinander (Lücke < 2 ×
#    Polster), gibt es EINEN gemeinsamen Schnittpunkt an der leisesten Stelle
#    der Wortnaht (kein Überlappen, keine Nachbarwort-Fragmente).
#  * Liegt eine echte Pause dazwischen (oder am Datei-Rand), bekommt jeder
#    Clip dieses Polster, auf die halbe Lücke begrenzt.
WORD_BOUNDARY_PAD_S = 0.08

# Suchradius um die Wortnaht für den gemeinsamen Schnittpunkt (leisester
# Punkt im Signal, begrenzt auf ein halbes Wort pro Seite). 0 = exakt in der
# Mitte der Naht schneiden, ohne im Signal zu suchen.
ENERGY_SNAP_RADIUS_S = 0.06

# Liegt ein Schnitt an einer Pause/dem Datei-Rand trotz Polster noch mitten
# in Sprache (whisperX-Zeitmarke zu spät bzw. zu früh), wird er bis zur
# ersten stillen Stelle verschoben — höchstens so weit. 0 = abgeschaltet.
BOUNDARY_EXTEND_MAX_S = 0.15

# Ein Komma trennt Clips nur, wenn danach mindestens diese Pause folgt.
# Beim schnellen Vorlesen wird an Kommas oft gar nicht pausiert; ein Schnitt
# dort zerlegt Sätze unnötig. Muss ein Satz wegen der Maximallänge trotzdem
# geteilt werden, wird weiterhin an einem Komma geschnitten. 0 = wie vor
# 0.24.0 (jedes Komma trennt, sobald die Mindestlänge erreicht ist).
COMMA_SPLIT_MIN_GAP_S = 0.15

# whisperX meldet Wortanfänge an pausenlosen Wortnähten oft zu spät (Praxis-
# test 0.24.0: Rest des Folgeworts hing am Ende des vorigen Clips, dem
# nächsten fehlte der Anfang). Der gemeinsame Schnittpunkt wird deshalb nur
# bis so viel VOR dem gemeldeten Anfang des Folgeworts gesucht. 0 = bis zum
# gemeldeten Anfang (0.24.1 suchte sogar bis zu einem halben Wort DAHINTER).
JUNCTION_START_LEAD_S = 0.05

# Mindestlänge (s), ab der ein Abschnitt unter der Sprachschwelle (p90 - 25 dB
# der Pegelhüllkurve) als ECHTE Pause im Audio gilt. Clip-Grenzen werden seit
# 0.25.0 bevorzugt dort gesetzt (whisperX-Lücken sind an Wortnähten um
# 0.1-0.4 s verspätet und deshalb unzuverlässig). Kurze Einbrüche (z.B.
# Verschlusslaute) bleiben darunter.
PAUSE_MIN_S = 0.08

# Wie weit (s) ein Clip-ANFANG höchstens nach vorn bis zum Ende der davor-
# liegenden echten Pause gezogen wird. whisperX meldet Satzanfänge im Median
# 0.09 s, im p90 0.26 s und bis zu 0.40 s zu spät ("Hallo": 0.28 s). Wird
# innerhalb dieser Strecke keine echte Pause gefunden, bleibt der Anfang
# unverändert. 0 = abgeschaltet.
START_EXTEND_MAX_S = 0.45

# --- Clip-Nachbearbeitung ---
SILENCE_TRIM_TOP_DB = 35     # librosa.effects.trim: alles leiser als (max_dB - top_db) wird an den Rändern abgeschnitten
# Obergrenze, wie viel der Rand-Trim pro Seite maximal wegschneiden darf.
# Schutz gegen leise Rand-Wörter (z.B. ein unbetontes "Sie"), die relativ zum
# lautesten Punkt im Clip fälschlich als Stille erkannt und sonst komplett
# mit weggeschnitten würden. Jetzt klein gehalten (statt alleinigem Schutz),
# weil WORD_BOUNDARY_PAD_S oben bereits gezielt Sicherheitsabstand vor dem
# ersten/nach dem letzten Wort schafft — der Trim muss nur noch das kleine
# bisschen Polster glätten, nicht mehr potenziell echten Wortinhalt retten.
SILENCE_TRIM_MAX_S = 0.0   # seit 0.24.0 aus: die Grenzen kommen aus der Audio-Analyse, der Trim schnitt leise Wortanfänge an
FADE_DURATION_S = 0.03       # Cosinus-Fade-in/-out an jedem Clip-Rand (seit 0.24.0 kurz: bei pausenlosen Schnitten würde ein 100-ms-Fade das erste/letzte Wort abdunkeln)

# --- Transkription ---
WHISPERX_MODEL = "large-v3"
# WHISPERX_LANGUAGE ist nur noch der Default-Wert für das Sprach-Dropdown in
# der GUI (Tab 3) — die tatsächlich verwendete Sprache kommt zur Laufzeit aus
# der Nutzerauswahl, siehe app.py.
WHISPERX_LANGUAGE = "de"

# Sprachen mit dediziertem whisperX-Alignment-Modell (Wort-Timestamps).
# Format: (Code, deutsches Label, englisches Label). Deutsch zuerst = Default.
SUPPORTED_TRANSCRIPTION_LANGUAGES = [
    ("de", "Deutsch", "German"),
    ("en", "Englisch", "English"),
    ("fr", "Französisch", "French"),
    ("es", "Spanisch", "Spanish"),
    ("it", "Italienisch", "Italian"),
    ("pt", "Portugiesisch", "Portuguese"),
    ("nl", "Niederländisch", "Dutch"),
    ("pl", "Polnisch", "Polish"),
    ("ru", "Russisch", "Russian"),
    ("uk", "Ukrainisch", "Ukrainian"),
    ("cs", "Tschechisch", "Czech"),
    ("sk", "Slowakisch", "Slovak"),
    ("hu", "Ungarisch", "Hungarian"),
    ("ro", "Rumänisch", "Romanian"),
    ("hr", "Kroatisch", "Croatian"),
    ("sl", "Slowenisch", "Slovenian"),
    ("el", "Griechisch", "Greek"),
    ("tr", "Türkisch", "Turkish"),
    ("da", "Dänisch", "Danish"),
    ("fi", "Finnisch", "Finnish"),
    ("no", "Norwegisch", "Norwegian"),
    ("he", "Hebräisch", "Hebrew"),
    ("ar", "Arabisch", "Arabic"),
    ("fa", "Persisch", "Persian"),
    ("vi", "Vietnamesisch", "Vietnamese"),
    ("ko", "Koreanisch", "Korean"),
    ("ja", "Japanisch", "Japanese"),
    ("zh", "Chinesisch", "Chinese"),
    ("hi", "Hindi", "Hindi"),
    ("ur", "Urdu", "Urdu"),
    ("ca", "Katalanisch", "Catalan"),
    ("gl", "Galizisch", "Galician"),
    ("eu", "Baskisch", "Basque"),
    ("ka", "Georgisch", "Georgian"),
    ("lv", "Lettisch", "Latvian"),
    ("tl", "Tagalog", "Tagalog"),
]
WHISPERX_COMPUTE_TYPE = "float16"  # bei RTX 2080 Ti (CUDA) sinnvoll; auf "int8" fallback für CPU
# Wie viele Audio-Chunks whisperX gleichzeitig verarbeitet. Höher = schneller,
# aber proportional mehr VRAM. whisperX' eigener Default (32) ist zu hoch,
# wenn parallel noch andere Modelle/Server (Demucs/UVR/Denoise) auf derselben
# GPU laufen -> "CUDA out of memory" bzw. "batch_size probably too large".
# Einstellbar im Einstellungen-Tab.
WHISPERX_BATCH_SIZE = 8

# --- Round-Trip-Check (Tab 4) ---
# Unabhängige zweite Transkription jedes fertigen Clips (per faster-whisper,
# OHNE Wort-Alignment — wir brauchen hier nur den reinen Text, kein Timing)
# zum Abgleich mit dem zugewiesenen Text. Deckt Fehler auf, die die
# eigentliche Segmentierung durchrutschen lässt (z.B. ein mit ins Audio
# gerutschtes Nachbarwort) — ein isoliert transkribierter Clip enthält dann
# ein Wort zu viel/zu wenig, was der Wort-Fehlerrate (WER) deutlich stärker
# auffällt als ein reiner Alignment-Konfidenzwert. Bewusst ein kleineres
# Modell als WHISPERX_MODEL (large-v3): hier zählt Tempo über viele Clips
# hinweg mehr als letzte Genauigkeit, und Fehler durch das kleinere Modell
# selbst wirken sich nur auf den EINEN Vergleichswert aus, nicht auf die
# eigentliche Transkription.
ROUNDTRIP_MODEL = "medium"
ROUNDTRIP_COMPUTE_TYPE = "float16"

# --- Automatisches Nachschneiden (Kontrollschleife, Tab 4) ---
# Für Clips unterhalb der Round-Trip-Warnschwelle: erweitertes Zeitfenster
# aus der Quelldatei, neu transkribieren+ausrichten, beste Wortfolge zum
# erwarteten Text suchen. Schlägt fehl (oder bringt keine Verbesserung),
# bleibt der Original-Clip unangetastet. RECLIP_MARGIN_S ist die Fenster-
# Erweiterung beim ERSTEN Versuch; jeder weitere Versuch verdoppelt sie
# (Versuch 2: 2×, Versuch 3: 3×, ...) bis RECLIP_MAX_ATTEMPTS erreicht ist.
RECLIP_MARGIN_S = 1.5
RECLIP_MAX_ATTEMPTS = 2

# --- Export ---
LJSPEECH_METADATA_FILENAME = "metadata.csv"  # Format: wav_filename|transcription

# --- Läufe (seit 0.26.2) ---
# Wie viele ÄLTERE Läufe (data/runs/...) nach einem Reset/Neustart behalten werden;
# 0 = alte Läufe werden sofort gelöscht (entspricht dem früheren Reset).
RUNS_KEEP = 2
# CLEAN_ON_EXIT (0.34.0): was beim Beenden (Strg+C, Terminal schließen, Knopf "Beenden" in Tab 5) mit dem AKTIVEN Lauf
# passiert. 0 = er bleibt erhalten (Verhalten 0.26.2–0.33.4), 1 = er wird gelöscht (GUI beim nächsten Start sauber),
# 2 = nur gelöscht, wenn er gesichert ist (Snapshot oder Export nach der letzten Änderung) oder leer, sonst
# erhalten (sicherer Modus gegen versehentliches Strg+C). Der Knopf "Beenden" fragt bei ungesichertem Stand nach.
CLEAN_ON_EXIT = 1

# --- Atem (seit 0.26.0, Erkennung mit Respiro-en, siehe modules/breath_detect.py) ---
# BREATH_REDUCE_DB: Atemzüge um so viele dB absenken (0 = aus). Wirkt in Tab 2
# (nach Trennung/Denoise) UND beim Zuschnitt in Tab 3 — dadurch profitieren auch
# schon bearbeitete Dateien, ohne Tab 2 erneut laufen zu lassen.
# BREATH_ROOMTONE: 1 = statt Absenken echten Raumton aus den Pausen einsetzen.
# BREATH_DETECT_THRESHOLD: Respiro-Schwelle (0.5; kleiner = empfindlicher,
# 1.0 = Erkennung ganz aus). In der Segmentierung zählen erkannte Atemzüge nie
# als Sprache (verschieben keine Schnitte mehr).
# BREATH_MIN_S: kürzere Atem-Treffer werden ignoriert.
BREATH_REDUCE_DB = 20.0
BREATH_ROOMTONE = 0
BREATH_DETECT_THRESHOLD = 0.5
BREATH_MIN_S = 0.15

# --- Sprecher-Auswahl (Tab 2b, seit 0.27.0) ---
# SPEAKER_WINDOW_S / SPEAKER_HOP_S: Länge und Schritt der Analyse-Fenster
# (kürzer = feiner bei Sprecherwechseln, aber unsicherer pro Fenster).
# SPEAKER_CLUSTER_DIST: Kosinus-Abstand, ab dem zwei Fenster zu verschiedenen
# Stimmen gehören (kleiner = mehr Gruppen, größer = weniger/gröber). Zu viele
# Gruppen sind unproblematisch (mehrere als Zielstimme ankreuzen), zu wenige
# würden zwei Sprecher vermischen.
SPEAKER_WINDOW_S = 1.5
SPEAKER_HOP_S = 0.5
SPEAKER_CLUSTER_DIST = 0.5
# SPEAKER_TARGET_MIN_SIM: Ähnlichkeit (Kosinus) einer Stimm-Gruppe zur gemerkten
# Zielstimme, ab der sie als Zielstimme gilt (0.30.0; alles andere wird entfernt).
# SPEAKER_AUTO_APPLY: 1 = Dateien ohne bestätigte Auswahl werden in Tab 3/Export
# automatisch nach der gemerkten Zielstimme bereinigt.
SPEAKER_TARGET_MIN_SIM = 0.55
SPEAKER_AUTO_APPLY = 1
# SPEAKER_WINDOW_MIN_SIM (0.30.1): Prüfung pro Fenster — Fenster der Zielgruppe mit
# geglätteter Ähnlichkeit unter diesem Wert gelten zusätzlich als fremd (0 = aus).
SPEAKER_WINDOW_MIN_SIM = 0.40
# SPEAKER_WINDOW_SELF (0.33.0): 1 = die Fenster-Prüfung vergleicht mit dem Fingerabdruck der gewählten
# Zielgruppe der Datei selbst (viele Minuten Material) statt mit dem gemerkten Referenz-Clip (oft nur Sekunden).

SPEAKER_WINDOW_SELF = 1

# --- Sprecher-Feinprüfung der fertigen Clips (seit 0.33.0, modules/clip_speaker.py) ---
# Kurze Fenster jedes Clips werden mit dem Fingerabdruck der Zielstimme verglichen; Fenster unter
# CLIPCHECK_MIN_SIM gelten als fremde Stimme (Einwürfe, Brummen am Clip-Rand). Markierte Clips bekommen in
# Tab 4 "👤", landen im One-Click-Export in "zu_pruefen" und werden vom automatischen Neu-Zuschnitt am Rand
# gekürzt (CLIPCHECK_TRIM = 1), wenn höchstens CLIPCHECK_MAX_TRIM_S wegfallen und mindestens
# CLIPCHECK_MIN_KEEP_S übrig bleiben. CLIPCHECK_MIN_SPEECH: Mindest-Sprachanteil eines Fensters.
# Erstwerte, nicht an echten Daten kalibriert (das Log nennt die Werte).
CLIPCHECK_ENABLED = 1
# Seit 0.33.2 zwei Verfahren: Tonhöhe/Pegel (modules/clip_pitch.py, Standard an) und die Stimm-Einbettung
# (CLIPCHECK_EMBED, Standard aus: bei 0,7-s-Fenstern zu ungenau, siehe 0.33.1). CLIPPITCH_SEMITONES: ab so vielen
# Halbtönen Abstand zum Referenz-Grundton der Quelldatei gilt ein stimmhafter Abschnitt als fremd (12 = eine Oktave;
# Frau ~200 Hz vs. Mann ~100 Hz = 12). CLIPPITCH_MIN_S: Mindestlänge des Abschnitts.
# CLIPPITCH_EDGE_S: liegt er so nah am Clip-Rand, gilt er als Rand-Einwurf (kürzbar).
CLIPCHECK_EMBED = 0
CLIPPITCH_ENABLED = 1
CLIPPITCH_SEMITONES = 8.0
# 0.33.3: nach oben größerer Abstand (bei Zielstimme >= 160 Hz), Abschnitte viel leiser als die Zielstimme ignorieren.
CLIPPITCH_UP_SEMITONES = 14.0
CLIPPITCH_MIN_REL_DB = -25.0
CLIPPITCH_MIN_S = 0.15
CLIPPITCH_EDGE_S = 0.35
CLIPCHECK_TRIM = 1
CLIPCHECK_WINDOW_S = 0.7
CLIPCHECK_HOP_S = 0.15
CLIPCHECK_MIN_SIM = 0.10
CLIPCHECK_MIN_SPEECH = 0.5
CLIPCHECK_MAX_TRIM_S = 4.0
CLIPCHECK_MIN_KEEP_S = 2.0   # = MIN_CLIP_DURATION_S: kürzere Clips entstehen durch das Herausschneiden nicht

# --- One-Click-Dataset (seit 0.32.0) ---
# ONECLICK_GOOD_MIN_SCORE: Round-Trip-Score, ab dem ein Clip in den Ordner "hochwertig" kommt
# (darunter "zu_pruefen"). ONECLICK_MUSIC_TO_REVIEW: 1 = Clips mit ♪ (Musik im Original) kommen
# immer nach "zu_pruefen". ONECLICK_RECLIP: 1 = Mangelhafte Clips werden automatisch neu geschnitten.
# Erstwerte, nicht kalibriert.
ONECLICK_GOOD_MIN_SCORE = 0.80
ONECLICK_MUSIC_TO_REVIEW = 1
ONECLICK_RECLIP = 1
# Perfekter Datensatz (0.35.0): Begrenzung auf die besten Clips der Klasse "hochwertig" bis zu dieser Gesamtlänge
# in Minuten (XTTS braucht mehr Material, RVC reicht weniger; RVC ist eine Teilmenge der XTTS-Auswahl).
# 0 = keine Begrenzung. ONECLICK_EXPORT_MODE: 0 = One-Click exportiert den perfekten Datensatz,
# 1 = One-Click exportiert alle Daten in zwei Ordnern (hochwertig / zu_pruefen, Verhalten bis 0.34.x).
# XTTS_EVAL_PERCENT (0.35.3): Anteil der Clips in metadata_eval.csv (xtts-finetune-webui nimmt 15 %); fester Zufalls-Startwert = reproduzierbar.
XTTS_EVAL_PERCENT = 15
PERFECT_XTTS_MIN = 120
PERFECT_RVC_MIN = 60
ONECLICK_EXPORT_MODE = 0
# Musik-Schnelltest vor UVR (0.35.1, nur One-Click mit UVR; siehe modules/music_prescreen.py).
# PRESCREEN_ENABLED: 1 = erst prüfen, welche Dateien Musik enthalten, und nur diese trennen.
# PRESCREEN_EDGE_S: Anfang und Ende jeder Datei, die immer per UVR-Stichprobe geprüft werden.
# PRESCREEN_MAX_PROBE_S: Obergrenze der Stichprobe je Datei (Sekunden). PRESCREEN_MIN_DYN_DB: Sprache hat Pausen;
# ein 4-s-Fenster mit kleinerem Abstand zwischen laut und leise als dieser Wert ist verdächtig (größer = misstrauischer).
# PRESCREEN_MIN_WINDOWS: so viele 0,5-s-Fenster mit Musik in der Stichprobe -> volle Trennung.
# PRESCREEN_FULL_FRAC: ist mehr als dieser Anteil der Datei verdächtig, wird gleich ganz getrennt.
PRESCREEN_ENABLED = 1
PRESCREEN_EDGE_S = 45
PRESCREEN_MAX_PROBE_S = 300
PRESCREEN_MIN_DYN_DB = 25.0
PRESCREEN_MIN_WINDOWS = 3
PRESCREEN_FULL_FRAC = 0.6

# --- CTC-Check (seit 0.28.0, läuft im Round-Trip-Knopf mit) ---
# Erzwungene Ausrichtung des Transkripts (wav2vec2-CTC, dasselbe Modell wie
# whisperX-Alignment). Befund -> Round-Trip-Score halbiert (rot, wird
# automatisch neu geschnitten). Erstwerte, nicht kalibriert.
# Rand-Check (modules/ctc_check.py): findet Extra-Audio am Clip-Anfang/-Ende,
# das nicht im Transkript steht (z.B. lautes "ARD", lange Pause, dann der Satz).
# CTC_CHECK_ENABLED: 1 = an. CTC_EXTRA_SPEECH_REL_DB: Pegel unter (90.-Perzentil
# minus dieser Wert) gilt als Stille. CTC_ISLAND_PAUSE_MIN_S: Mindestlänge der
# Pause hinter dem Randstück. CTC_ISLAND_MAX_S: längstes Randstück, das noch als
# "Extra" gilt. CTC_EXTRA_CHARS_MIN: so viele überzählige Buchstaben in der
# CTC-Dekodierung gelten als Befund. Erstwerte, nicht kalibriert.
CTC_CHECK_ENABLED = 1
CTC_EXTRA_SPEECH_REL_DB = 30.0
CTC_ISLAND_PAUSE_MIN_S = 0.5
CTC_ISLAND_MAX_S = 1.5
CTC_EXTRA_CHARS_MIN = 4
