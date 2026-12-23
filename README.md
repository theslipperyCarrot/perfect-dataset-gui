# 🎙️ Perfect Dataset GUI

A local Gradio tool that turns raw recordings (e.g. audiobook/podcast material)
into a clean, training-ready audio dataset for **XTTS** fine-tuning and
**RVC** training — from raw file to finished, exported dataset in one
continuous pipeline.

Bilingual interface (German/English), German as default.

## About this project

This tool was built entirely in dialogue with **Claude** (Anthropic) — from
the initial project structure to individual bugfixes. I deliberately bring
little domain expertise in audio processing/ML myself; the technical
decisions, the code, and the debugging work come practically entirely from
Claude, while I tested, gave feedback, and set the direction. That also
means there may be places an experienced developer would solve
differently/better — hints, pull requests, and criticism are explicitly
welcome.

## Screenshots

## Pipeline

1. **Import** — Upload audio files (single, multiple, or a whole folder),
   automatic conversion to mono + a consistent sample rate.
2. **Music/Noise Removal** — Separate out music/background noise, via
   **UVR** (`audio-separator`, BS-Roformer model, default since 0.31.0, cleaner but
   needs its own server, see Installation below) or **Demucs** (`htdemucs_ft`,
   no extra install; leaves more music in the speech track), with optional additional DeepFilterNet
   denoising and attenuation of breaths (detected with Respiro-en; setting
   `BREATH_REDUCE_DB`, 20 dB by default, optionally replaced by room tone). Step "Clean pauses" (0.31.0): music residue in speech pauses (20–30 dB below
   speech by default) is overwritten with clean room tone from the same recording;
   speech stays bit-identical. Two ways to handle music (0.31.3): **remove music** (the engine
   separates it out, speech is kept; clips that had music before get a ♪ in Tab 4) or **cut out music** (the engine only
   measures where music is; the original is used and clips with music are discarded in Tab 3; not calibrated, see
   `[music]` log lines). A
   cheap level-based pre-check skips longer stretches of pure silence
   (intro/outro/pauses ≥2s) before the actual separation, without shifting
   the timeline.
   **2b. Choose speaker** (optional) — for recordings with several voices:
   the cleaned audio is split into short windows, each gets a voice
   fingerprint (ECAPA, speechbrain), similar voices are grouped. You listen
   to examples, tick the target voice, and everything else is treated as
   "foreign" and not cut into clips in Tab 3. The chosen target voice is
   remembered and applied automatically to all other files (all other voices
   removed, also those that only appear in later files).
3. **Segmentation + Transcription** — Silero VAD detects speech segments,
   whisperX transcribes with word timestamps; clips are built from word
   boundaries, and the actual cut points are placed using the audio signal
   (at real pauses detected in the audio itself, since whisperX word times are
   often late; otherwise a shared cut at the quietest spot between directly
   adjoining words), with a short cosine fade at the edges.
4. **Review** — (the round-trip check also flags extra audio at clip edges that is not in the transcript, e.g. a loud "ARD" followed by a long pause; "Re-cut poor clips" trims/re-cuts them; the round-trip button re-scores only red and changed clips, a second button re-scores all; column ♪ + filter show clips that had music in the original; button "Delete all clips with ♪") All clips in one editable table: correct the transcript
   directly, optional NISQA quality score + whisperX confidence (both
   highlighted red for poor values), delete individual clips. A display filter hides good clips (all / poor only / suspicious only), so that only the clips that need attention remain in a long list.
5. **Export** — Creates a permanent folder `output/<speaker>_<date>_<time>/`
   (never deleted by the application) containing `ungeschnitten/` (cleaned,
   uncut version with the target speaker only, one WAV per source file),
   `RVC/` (WAV clips) and `XTTS/` (LJSpeech: `wavs/` + `metadata.csv`);
   clips are uniformly loudness-normalized (LUFS).

**One-Click dataset (0.32.0)** — In Tab 1, enter the speaker name, upload the recordings and a
short reference clip containing *only* the target voice (10–60 s), then press "⚡ Create
one-click dataset". With the default settings (UVR, denoise, clean pauses, breaths, music removed by
the engine) it runs automatically: clean → keep only the reference voice (Tab 2b skipped) → segment +
transcribe → round-trip → automatic re-cut → export into **two folders**: `hochwertig/`
(round-trip score ≥ `ONECLICK_GOOD_MIN_SCORE`, no ♪) and `zu_pruefen/` (with `pruefliste.csv` listing
the reason per clip). The result also stays in Tab 4 for manual checks; "Export into two folders"
in Tab 5 repeats the split export after corrections. Not calibrated — the thresholds are in Settings (group Export).

**Perfect dataset export (0.35.0)** — Tab 5 has three exports: *Export perfect dataset* (only clips of class `hochwertig`, best first, limited to `PERFECT_XTTS_MIN` = 120 min for XTTS and `PERFECT_RVC_MIN` = 60 min for RVC, spread across the source files), *Export all data* and *Export all data into two folders*. One-Click now exports the perfect dataset (`ONECLICK_EXPORT_MODE` = 1 restores the two-folder export). The log states how far the amount was limited.

**Quit button + clean exit (0.34.0)** — On exit (Ctrl+C, closing the terminal, new "⏻ Quit" button in Tab 5) the active run is deleted so the GUI starts clean next time (setting `CLEAN_ON_EXIT`: 1 = delete, 0 = keep, 2 = delete only if saved). "Saved" = a snapshot or export was made after the last change; if not, the Quit button asks whether to create a snapshot first. Older runs, snapshots, `output/` and settings are never deleted. Ctrl+C does not ask.

**Speaker check of clips + several reference files (0.33.0)** — The reference field in Tab 1 accepts
one or *several* files (e.g. many short clips from an earlier run; 15–60 s in total is best). After
cutting, every clip is checked in short windows against the target voice of its source file; clips
with a foreign voice (interjection or humming at the edge) get 👤 in Tab 4 (A = start, E = end,
M = middle, ! = whole clip) and land in `zu_pruefen`. "Auto-recut deficient clips" cuts a foreign
voice at the clip edge out (switchable: `CLIPCHECK_TRIM`; whole check: `CLIPCHECK_ENABLED`).
Thresholds are not calibrated — the log prints the values.

Also included: a snapshot/restore system for the data state, a reset
function, and automatic reset on exit.

## Requirements

- **Linux** (tested on Linux Mint/Zorin; other distros should work, possibly
  with a different package manager for FFmpeg)
- **NVIDIA GPU + current driver** strongly recommended (CUDA acceleration
  for Demucs/whisperX/DeepFilterNet/NISQA). A CPU option exists in the
  segmentation tab but is not currently fully tested/optimized.
- **[uv](https://docs.astral.sh/uv/)** as the Python package manager
- **FFmpeg**: `sudo apt install ffmpeg` (Debian/Ubuntu-based; use
  `dnf`/`pacman`/... accordingly on other distros)
- **Internet on first start** — Demucs, whisperX, Silero VAD, DeepFilterNet,
  and NISQA model weights are downloaded on the first run (several GB) and
  cached locally afterward. The breath detector Respiro-en (35 MB) is
  downloaded to `models/` on first use, the voice model for Tab 2b
  (speechbrain ECAPA, ~80 MB) likewise.

## Installation

Three separate Python environments: the main GUI, the NISQA quality server,
and the denoise server (DeepFilterNet) — both as their own independent
venvs, since they have dependencies incompatible with the main project (see
the `requirements.txt` comments). A fourth, **optional** environment adds the
UVR separation engine.

```
# Main GUI
uv venv
uv pip install -r requirements.txt

# NISQA server (separate, own venv)
bash nisqa_server/install.sh

# Denoise server (separate, own venv)
bash denoise_server/install.sh

# Separator server (optional, separate, own venv) — only needed for the UVR
# engine in Tab 2; Demucs works without this
bash separator_server/install.sh
```

Without the separator server installed, Tab 2 still works normally with
Demucs — the UVR option just isn't available until you install it.

## Starting

```
bash START.sh
```

Everything printed to the console is also written to `logs/pdg_YYYY-MM-DD_HHMMSS.log` (one file per GUI start, kept for 14 days, not part of the repo) — please attach the relevant lines when reporting a problem.

Starts all servers (NISQA + Denoise in the background, then the main GUI)
and opens the GUI at `http://127.0.0.1:7860`. On error, the terminal window
stays open (even when started via double-click) so the message stays
readable.

To stop: `Ctrl+C` in the terminal. Nothing is deleted any more: every pass
lives in its own folder `data/runs/<date_time>/` (`data/current` points to the
active one) and is still there at the next start. **Reset** (Settings tab, or
the **Reset and restart** button at the end of Tab 5) starts a new empty run;
older runs are kept according to the setting *Older runs to keep* and can be
re-activated in the Settings tab. Use **Snapshot** (Settings tab) for
permanent backups.

## Configuration

Central settings (sample rates, thresholds, model selection, target
directories) in `config.py` — explained there with comments for what each
value does. Workflow parameters that affect the result (clip length,
trim/padding, thresholds, target loudness, ...) can additionally be
adjusted live in the GUI's **⚙️ Settings** tab, without touching code —
overrides are saved to `settings.json` and survive a reset. `config.py`
stays the factory default/fallback; purely technical settings (server
ports/URLs, paths, sample rate, model filenames) are only in `config.py`.

## Known Limitations

- Only tested as practical with an NVIDIA GPU; a CPU mode exists, but
  `WHISPERX_COMPUTE_TYPE` is hardcoded to `float16`, which doesn't work well
  on CPU (would need to be switched to `int8`).
- `torch`/`torchaudio` are pinned to a specific version (see
  `requirements.txt`), since several dependencies (Demucs fork,
  DeepFilterNet, whisperX/pyannote) aren't consistently compatible with the
  latest `torchaudio` APIs. Compatibility layer for this:
  `modules/torchaudio_compat.py`.
- NISQA server runs on port 8050, denoise server on port 8051, separator
  server on port 8052 (all changeable in `config.py`).
- The UVR separation engine (`audio-separator`) is a recent addition and
  more compute-intensive than Demucs; it hasn't been tested here on real
  hardware yet.

Details on version history: [CHANGELOG.md](CHANGELOG.md).

## License

MIT — see [LICENSE](LICENSE). Free to use, modify, and redistribute, including
commercially, with attribution.

Breath detection uses the Respiro-en model/network definition (MIT,
© 2024 DongYANG, https://github.com/ydqmkkx/respiro-en).
Voice grouping (Tab 2b) uses speechbrain (Apache-2.0) with the pretrained
ECAPA-TDNN model `speechbrain/spkrec-ecapa-voxceleb`.

---

# 🎙️ Perfect Dataset GUI (Deutsch)

Ein lokales Gradio-Tool, das aus Rohaufnahmen (z.B. Hörbuch-/Podcast-Material)
einen sauberen, trainingsfertigen Audio-Datensatz für **XTTS**-Finetuning und
**RVC**-Training macht — von der Rohdatei bis zum fertigen, exportierten
Datensatz in einer durchgehenden Pipeline.

Oberfläche zweisprachig (Deutsch/Englisch), Deutsch als Standard.

## Über dieses Projekt

Dieses Tool ist komplett im Dialog mit **Claude** (Anthropic) entstanden — von
der ersten Projektstruktur bis zu den einzelnen Bugfixes. Ich selbst bringe
dabei bewusst wenig Fachwissen in Audio-Verarbeitung/ML mit; die technischen
Entscheidungen, der Code und die Debugging-Arbeit stammen praktisch komplett
von Claude, ich habe getestet, Rückmeldung gegeben und die Richtung
vorgegeben. Das heißt auch: Es kann Stellen geben, die ein erfahrener
Entwickler anders/besser lösen würde — Hinweise, Pull Requests und Kritik
sind ausdrücklich willkommen.

## Screenshots

## Pipeline

1. **Import** — Audiodateien (einzeln, mehrfach oder ganzer Ordner) hochladen,
   automatische Konvertierung auf Mono + einheitliche Samplerate.
2. **Music/Noise Removal** — Musik/Hintergrundgeräusche heraustrennen, wahlweise
   per **UVR** (`audio-separator`, BS-Roformer-Modell, seit 0.31.0 Standard, sauberer,
   braucht eigenen Server, siehe Installation unten) oder **Demucs**
   (`htdemucs_ft`, keine Zusatzinstallation; lässt mehr Musik in der Sprachspur), optional zusätzliches
   DeepFilterNet-Denoising und Absenkung von Atemzügen (Erkennung mit Respiro-en; Einstellung
   `BREATH_REDUCE_DB`, standardmäßig 20 dB, optional Raumton-Ersatz). Schritt „Pausen säubern“ (0.31.0): Musikreste in Sprechpausen
   (standardmäßig 20–30 dB unter der Sprache) werden mit sauberem Raumton aus
   derselben Aufnahme überschrieben; die Sprache bleibt bit-identisch. Zwei Wege für Musik (0.31.3): **herausrechnen** (die Engine
   trennt sie heraus, Sprache bleibt erhalten; Clips, die vorher Musik hatten, werden in Tab 4 mit ♪ markiert) oder **herausschneiden** (die Engine
   misst nur, wo Musik ist; ausgegeben wird das Original, und Clips mit Musik werden in Tab 3 verworfen; nicht kalibriert, siehe
   Log-Zeilen `[music]`). Eine günstige Pegel-Vorprüfung überspringt längere Strecken
   reiner Stille (Intro/Outro/Pausen ≥2s) vor der eigentlichen Trennung,
   ohne die Zeitachse zu verschieben.
   **2b. Sprecher wählen** (optional) — bei Aufnahmen mit mehreren Stimmen:
   die bereinigte Aufnahme wird in kurze Fenster geteilt, jedes bekommt einen
   Stimm-Fingerabdruck (ECAPA, speechbrain), ähnliche Stimmen werden
   gruppiert. Du hörst Beispiele, hakst die Zielstimme an, alles andere gilt
   als „fremd“ und wird in Tab 3 nicht in Clips geschnitten. Die gewählte
   Zielstimme wird gemerkt und automatisch auf alle weiteren Dateien angewendet
   (alle anderen Stimmen entfernt, auch solche, die nur in späteren Dateien
   vorkommen).
3. **Segmentierung + Transkription** — Silero VAD erkennt Sprachabschnitte,
   whisperX transkribiert mit Wort-Timestamps; Clips werden aus Wortgrenzen
   gebaut, die tatsächlichen Schnittpunkte werden anhand des Audiosignals
   gesetzt (an echten, im Audio selbst erkannten Pausen, weil die whisperX-Wortzeiten oft
   verspätet sind; sonst gemeinsamer Schnitt an der leisesten Stelle zwischen
   direkt aneinandergrenzenden Wörtern), mit kurzem
   Cosinus-Fade an den Rändern.
4. **Review** — (der Round-Trip-Check markiert zusätzlich Extra-Audio an den Clip-Rändern, das nicht im Transkript steht, z.B. ein lautes „ARD“ mit langer Pause dahinter; „Mangelhafte Clips neu schneiden“ trimmt/schneidet sie neu; der Round-Trip-Button bewertet nur rote und geänderte Clips neu, ein zweiter Button alle; Spalte ♪ + Filter zeigen Clips, die im Original Musik hatten; Button „Alle Clips mit ♪ löschen“) alle Clips in einer bearbeitbaren Tabelle: Transkript direkt
   korrigieren, optional NISQA-Qualitätsbewertung + whisperX-Konfidenz
   (beide rot markiert bei schlechten Werten), einzelne Clips löschen. Ein Anzeige-Filter blendet gute Clips aus (alle / nur mangelhafte / nur auffällige), damit in langen Listen nur übrig bleibt, was Aufmerksamkeit braucht.
5. **Export** — legt einen dauerhaften Ordner `output/<Sprecher>_<Datum>_<Zeit>/`
   an (wird von der Anwendung nie gelöscht) mit `ungeschnitten/` (bereinigte,
   ungeschnittene Version nur mit der Zielstimme, eine WAV pro Quelldatei),
   `RVC/` (WAV-Clips) und `XTTS/` (LJSpeech: `wavs/` + `metadata.csv`);
   Clips einheitlich lautstärke-normalisiert (LUFS).

**One-Click-Dataset (0.32.0)** — In Tab 1 den Sprecher-Namen eintragen, die Aufnahmen und einen
kurzen Referenz-Clip mit *nur* der Zielstimme (10–60 s) hochladen und „⚡ One-Click-Dataset erzeugen“ drücken.
Mit den Standard-Einstellungen (UVR, Denoise, Pausen säubern, Atem, Musik von der Engine herausgerechnet)
läuft alles automatisch: bereinigen → nur die Referenz-Stimme behalten (Tab 2b entfällt) → segmentieren +
transkribieren → Round-Trip → automatisch neu schneiden → Export in **zwei Ordner**: `hochwertig/`
(Round-Trip-Score ≥ `ONECLICK_GOOD_MIN_SCORE`, kein ♪) und `zu_pruefen/` (mit `pruefliste.csv`, Grund je Clip).
Das Ergebnis bleibt zur Nachkontrolle in Tab 4; „Export in zwei Ordner“ in Tab 5 wiederholt den geteilten
Export nach Korrekturen. Nicht kalibriert — die Schwellen stehen in den Einstellungen (Gruppe Export).

**Export „Perfekter Datensatz“ (0.35.0)** — Tab 5 hat drei Exporte: *Perfekten Datensatz exportieren* (nur Clips der Klasse `hochwertig`, die besten zuerst, begrenzt auf `PERFECT_XTTS_MIN` = 120 min für XTTS und `PERFECT_RVC_MIN` = 60 min für RVC, über die Quelldateien verteilt), *Export aller Daten* und *Export aller Daten in zwei Ordner*. One-Click exportiert jetzt den perfekten Datensatz (`ONECLICK_EXPORT_MODE` = 1 stellt den Export in zwei Ordner wieder her). Das Log nennt, auf welche Menge begrenzt wurde.

**Beenden-Knopf + sauberes Beenden (0.34.0)** — Beim Beenden (Strg+C, Terminal schließen, neuer Knopf „⏻ Beenden“ in Tab 5) wird der aktive Lauf gelöscht, damit die GUI beim nächsten Start sauber ist (Einstellung `CLEAN_ON_EXIT`: 1 = löschen, 0 = behalten, 2 = nur löschen, wenn gesichert). „Gesichert“ = nach der letzten Änderung wurde ein Snapshot oder Export gemacht; sonst fragt der Knopf, ob vorher ein Snapshot erstellt werden soll. Ältere Läufe, Snapshots, `output/` und Einstellungen werden nie gelöscht. Strg+C fragt nicht nach.

**Sprecher-Prüfung der Clips + mehrere Referenz-Dateien (0.33.0)** — Das Referenz-Feld in Tab 1 nimmt eine
oder *mehrere* Dateien (z. B. viele kurze Clips aus einem früheren Lauf; insgesamt 15–60 s sind ideal).
Nach dem Schneiden wird jeder Clip in kurzen Fenstern mit der Zielstimme seiner Quelldatei verglichen;
Clips mit Fremdstimme (Einwurf oder Brummen am Rand) bekommen in Tab 4 ein 👤 (A = Anfang, E = Ende,
M = mitten, ! = ganzer Clip) und landen in `zu_pruefen`. „Mangelhafte Clips automatisch neu schneiden“
schneidet eine Fremdstimme am Clip-Rand heraus (abschaltbar: `CLIPCHECK_TRIM`; die ganze Prüfung:
`CLIPCHECK_ENABLED`). Die Schwellen sind nicht kalibriert — das Log nennt die Werte.

Dazu: Snapshot-/Restore-System für den Datenstand, Reset-Funktion,
automatischer Reset beim Beenden.

## Voraussetzungen

- **Linux** (getestet auf Linux Mint/Zorin; andere Distros sollten
  funktionieren, ggf. anderer Paketmanager für FFmpeg)
- **NVIDIA-GPU + aktueller Treiber** dringend empfohlen (CUDA-Beschleunigung
  für Demucs/whisperX/DeepFilterNet/NISQA). Eine CPU-Option existiert im
  Segmentierungs-Tab, ist aber aktuell nicht durchgetestet/optimiert.
- **[uv](https://docs.astral.sh/uv/)** als Python-Paketmanager
- **FFmpeg**: `sudo apt install ffmpeg` (Debian/Ubuntu-basiert; bei anderen
  Distros entsprechend `dnf`/`pacman`/...)
- **Internet beim ersten Start** — Demucs-, whisperX-, Silero-VAD-,
  DeepFilterNet- und NISQA-Modellgewichte werden beim ersten Lauf
  heruntergeladen (mehrere GB) und danach lokal gecacht. Der Atemdetektor
  Respiro-en (35 MB) wird beim ersten Gebrauch nach `models/` geladen, ebenso
  das Stimm-Modell für Tab 2b (speechbrain ECAPA, ~80 MB).

## Installation

Drei getrennte Python-Umgebungen: die Haupt-GUI, der NISQA-Qualitäts-Server
und der Denoise-Server (DeepFilterNet) — beide als eigene, unabhängige venvs,
da sie mit dem Hauptprojekt inkompatible Abhängigkeiten haben (siehe
`requirements.txt`-Kommentare). Eine vierte, **optionale** Umgebung bringt
die UVR-Trenn-Engine dazu.

```
# Haupt-GUI
uv venv
uv pip install -r requirements.txt

# NISQA-Server (separat, eigene venv)
bash nisqa_server/install.sh

# Denoise-Server (separat, eigene venv)
bash denoise_server/install.sh

# Separator-Server (optional, separat, eigene venv) — nur für die UVR-Engine
# in Tab 2 nötig, Demucs funktioniert auch ohne
bash separator_server/install.sh
```

Ohne installierten Separator-Server funktioniert Tab 2 weiterhin ganz normal
mit Demucs — die UVR-Option ist dann einfach nicht wählbar, bis installiert.

## Starten

```
bash START.sh
```

Alles, was in der Konsole ausgegeben wird, steht zusätzlich in `logs/pdg_JJJJ-MM-TT_HHMMSS.log` (eine Datei je GUI-Start, 14 Tage aufbewahrt, nicht Teil des Repos) — bei Problemen bitte die passenden Zeilen mitschicken.

Startet alle Server (NISQA + Denoise im Hintergrund, dann die Haupt-GUI) und
öffnet die GUI unter `http://127.0.0.1:7860`. Bei einem Fehler bleibt das
Terminal-Fenster offen (auch bei Start per Doppelklick), damit die Meldung
lesbar ist.

Zum Beenden: `Strg+C` im Terminal. Es wird nichts mehr gelöscht: jeder
Durchgang liegt in einem eigenen Ordner `data/runs/<Datum_Zeit>/` (`data/current`
zeigt auf den aktiven) und ist beim nächsten Start wieder da. **Zurücksetzen**
(Tab „Einstellungen“ oder **Reset und Neustart** am Ende von Tab 5) beginnt
einen neuen, leeren Lauf; ältere Läufe bleiben gemäß der Einstellung
*Behaltene ältere Läufe* erhalten und lassen sich im Tab „Einstellungen“ wieder
aktivieren. Für dauerhafte Sicherungen den **Snapshot** (Tab „Einstellungen“) nutzen.

## Konfiguration

Zentrale Einstellungen (Samplerates, Schwellwerte, Modell-Auswahl,
Zielverzeichnisse) in `config.py` — dort mit Kommentar erklärt, wofür jeder
Wert steht. Workflow-Parameter, die das Ergebnis beeinflussen (Clip-Länge,
Trim/Padding, Schwellwerte, Ziel-Lautstärke, ...), lassen sich zusätzlich
live im GUI-Tab **⚙️ Einstellungen** anpassen, ohne Code anzufassen —
Überschreibungen werden in `settings.json` gespeichert und überstehen einen
Reset. `config.py` bleibt die Werkseinstellung/der Fallback; rein
Technisches (Server-Ports/-URLs, Pfade, Samplerate, Modell-Dateinamen)
steht nur in `config.py`.

## Bekannte Einschränkungen

- Nur mit NVIDIA-GPU praxistauglich getestet; CPU-Modus vorhanden, aber
  `WHISPERX_COMPUTE_TYPE` ist fest auf `float16` gestellt, was auf CPU nicht
  gut funktioniert (müsste auf `int8` umgestellt werden).
- `torch`/`torchaudio` sind auf eine bestimmte Version gepinnt (siehe
  `requirements.txt`), da mehrere Abhängigkeiten (Demucs-Fork, DeepFilterNet,
  whisperX/pyannote) nicht durchgängig mit den neuesten `torchaudio`-APIs
  kompatibel sind. Kompatibilitätsschicht dafür: `modules/torchaudio_compat.py`.
- NISQA-Server läuft auf Port 8050, Denoise-Server auf Port 8051,
  Separator-Server auf Port 8052 (alle in `config.py` änderbar).
- Die UVR-Trenn-Engine (`audio-separator`) ist neu dazugekommen und
  rechenintensiver als Demucs; bisher nicht auf echter Hardware getestet.

Details zur Versionshistorie: [CHANGELOG.md](CHANGELOG.md).

## Lizenz

MIT — siehe [LICENSE](LICENSE). Freie Nutzung, Veränderung und Weitergabe,
auch kommerziell, mit Namensnennung.

Die Atemerkennung nutzt Modell/Netzdefinition von Respiro-en (MIT,
© 2024 DongYANG, https://github.com/ydqmkkx/respiro-en).
Die Stimm-Gruppierung (Tab 2b) nutzt speechbrain (Apache-2.0) mit dem vortrainierten
ECAPA-TDNN-Modell `speechbrain/spkrec-ecapa-voxceleb`.
