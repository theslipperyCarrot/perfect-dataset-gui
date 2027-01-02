"""
Übersetzungen für die Perfect Dataset GUI. Deutsch ist der Default.
Templates mit {platzhaltern} werden in app.py mit den aktuellen
config.py-Werten formatiert (Samplerate, Schwellwerte etc.), da die
sich nicht je Sprache unterscheiden, nur der umgebende Text.
"""

STRINGS = {
    "de": {
        "app_subtitle": "Der perfekte Audio-Datensatz für XTTS & RVC.",
        "workstandard_line": (
            "Interner Arbeitsstandard: **{sr} Hz**, Mono. "
            "Export-Ziele: XTTS ({xtts} Hz), RVC ({rvc} Hz)."
        ),
        "settings_title": "⚙️ Einstellungen",
        "language_label": "Sprache der Oberfläche",
        "input_language_label": "Sprache der Eingangs-Audios",
        "settings_snapshot_desc": (
            "**Snapshot**: sichert den aktuellen `data/`-Stand versioniert, unabhängig "
            "vom Reset (Reset und Läufe rühren Snapshots nicht an). **Wiederherstellen** ersetzt den aktuellen Stand "
            "komplett durch den gewählten Snapshot."
        ),
        "snapshot_label_placeholder": "z.B. 'erste_10_kapitel'",
        "snapshot_label_label": "Label (optional)",
        "snapshot_create_btn": "📸 Snapshot erstellen",
        "snapshot_dropdown_label": "Vorhandene Snapshots",
        "snapshot_restore_btn": "⏪ Wiederherstellen",
        "snapshot_delete_btn": "🗑️ Löschen",
        "snapshot_log_label": "Snapshot-Log",
        "reset_confirm_label": "Ja, neuen Lauf beginnen (bisheriger Lauf bleibt gemäß Einstellung erhalten)",
        "reset_btn": "Zurücksetzen",
        "reset_log_label": "Reset-Log",
        "tab1_title": "1. Import",
        "tab1_desc": (
            "Lade die Rohaufnahmen hoch — einzeln/mehrfach auswählen oder "
            "gleich einen ganzen Ordner. Alle Dateien werden auf Mono + "
            "{sr} Hz gebracht und als WAV abgelegt."
        ),
        "file_input_label": "Audiodateien (Mehrfachauswahl)",
        "folder_input_label": "...oder ganzen Ordner wählen",
        "import_btn": "Importieren",
        "import_path_btn": "Ordner per Pfad importieren",
        "folder_path_label": "Ordnerpfad (Import ohne Upload, empfohlen bei vielen/großen Dateien)",
        "folder_path_placeholder": "/mnt/KI/Aufnahmen/Hoerbuch",
        "folder_path_info": "Liest alle Audiodateien des Ordners (inkl. Unterordner) direkt von der Platte — kein Browser-Upload, keine Kopie nach /tmp. Gilt für „Ordner per Pfad importieren“ und für One-Click. Bereits importierte Dateien werden übersprungen.",
        "merge_desc": "#### Exporte zusammenführen\nWurde in mehreren Durchläufen exportiert, werden hier die gewählten Ordner aus `output/` zu **einem** Datensatz mit einer gemeinsamen `metadata.csv` vereint (XTTS + RVC; bei „zwei Ordnern“ nur `hochwertig/`). Die Quell-Exporte bleiben unverändert.",
        "merge_sel_label": "Export-Ordner (output/)",
        "merge_name_label": "Name des zusammengeführten Datensatzes",
        "merge_refresh_btn": "Liste aktualisieren",
        "merge_btn": "Ausgewählte Exporte zusammenführen",
        "log_label": "Log",
        "raw_table_label": "Importierte Rohdateien",
        "file_col": "Datei",
        "tab2_title": "2. Audio bereinigen",
        "tab2_desc": (
            "Bereinigt alle importierten Rohdateien: Musik/Hintergrund entfernen "
            "(wahlweise per Demucs oder UVR/audio-separator), Rauschen entfernen "
            "(DeepFilterNet) und Atemzüge absenken — jeder Schritt einzeln wählbar. "
            "Läuft auf GPU deutlich schneller. "
            "(Braucht FFmpeg als Systemabhängigkeit: `sudo apt install ffmpeg`, "
            "falls noch nicht vorhanden.)"
        ),
        "engine_label": "Trenn-Engine",
        "engine_opt_demucs": "Demucs (htdemucs_ft, schnell)",
        "engine_opt_uvr": "UVR / audio-separator (BS-Roformer, oft sauberer)",
        "engine_info": (
            "UVR (Ultimate Vocal Remover, hier über das Paket audio-separator) "
            "trennt deutlich sauberer (Standard seit 0.31.0), braucht aber eine "
            "eigene, separate "
            "Installation: bash separator_server/install.sh — ohne die läuft "
            "diese Option auf einen klaren Fehler statt eines stillen Fallbacks."
        ),
        "denoise_checkbox_label": "Zusätzliches Denoising (DeepFilterNet)",
        "steps_label": "Was soll erledigt werden?",
        "steps_info": "Alles Angehakte läuft nacheinander pro Datei. Abgewählte Schritte werden übersprungen (z.B. nur Atem absenken bei einer schon sauberen Aufnahme). Der Atem-Schritt nutzt die Werte aus den Einstellungen (Standard 20 dB); Tab 3 behandelt Atem unabhängig davon nach der Einstellung „Atemzüge absenken“ (0 = auch dort aus).",
        "step_separate": "Musik/Hintergrund entfernen (Trenn-Engine unten)",
        "step_denoise": "Rauschen entfernen (DeepFilterNet)",
        "step_breath": "Atemzüge absenken (Respiro-en)",
        "music_mode_label": "Umgang mit Musik",
        "setting_MUSIC_MARK_ABS_DB_label": "Musik (♪): höchstens … dB unter Sprechpegel",
        "setting_MUSIC_MARK_ABS_DB_info": "Die Nicht-Sprach-Spur der Trenn-Engine muss in einem 0,5-s-Fenster höchstens so viele dB unter dem Sprechpegel liegen, sonst ist es nur Raumrauschen. Größer = empfindlicher.",
        "setting_MUSIC_MARK_FLOOR_DB_label": "Musik (♪): mindestens … dB über Ruhe-Boden",
        "setting_MUSIC_MARK_FLOOR_DB_info": "Die Nicht-Sprach-Spur muss so weit über ihrem eigenen Ruhe-Pegel dieser Datei liegen. Kleiner = empfindlicher.",
        "setting_MUSIC_MARK_MIN_FRAC_label": "Musik (♪): Mindestanteil des Clips",
        "setting_MUSIC_MARK_MIN_FRAC_info": "Ein Clip gilt als „mit Musik“ (♪ in Tab 4; im Modus „herausschneiden“ wird er verworfen), wenn mindestens dieser Anteil seiner Fenster Musik hatte (0,05 = 5 %).",
        "music_mode_opt1": "Musik herausrechnen (Engine trennt, Sprache bleibt erhalten)",
        "music_mode_opt2": "Musik herausschneiden (Original ohne Trennung, Clips mit Musik werden verworfen)",
        "music_mode_info": "Herausrechnen: die Trenn-Engine rechnet die Musik aus der Aufnahme; Clips, die vorher Musik hatten, bekommen in Tab 4 ein ♪. Herausschneiden: die Engine misst nur, wo Musik ist; es wird das Original verwendet, und Clips mit Musik werden in Tab 3 gleich verworfen. Erkennung noch nicht kalibriert — siehe Log-Zeilen [music].",
        "review_col_music": "♪ 👤",
        "review_filter_music": "Nur Clips mit Musik im Original (♪)",
        "roundtrip_all_btn": "Alle Clips neu bewerten (auch grüne, unveränderte)",
        "music_delete_btn": "🗑 Alle Clips mit ♪ löschen",
        "oneclick_title": "⚡ One-Click-Dataset",
        "oneclick_desc": (
            "Aus Aufnahmen **ein fertiges Dataset mit einem Klick**: Lade oben die Aufnahmen hoch, nenne die Stimme "
            "und lade einen **kurzen Clip nur mit der Zielstimme** (10–60 s, keine Musik, keine zweite Stimme) als Referenz hoch. "
            "Dann läuft alles automatisch mit den Standard-Einstellungen: Audio bereinigen (UVR, Denoise, Pausen säubern, Atem) → "
            "nur die Referenz-Stimme behalten (Tab 2b wird übersprungen) → Segmentieren + Transkribieren → Round-Trip → "
            "automatisch neu schneiden → Export des **perfekten Datensatzes** (nur die besten „hochwertig“-Clips, begrenzt auf eine sinnvolle Menge für XTTS und RVC; "
            "Einstellung `ONECLICK_EXPORT_MODE` = 1 stattdessen: alle Daten in **zwei Ordnern** `hochwertig/` und `zu_pruefen/`). "
            "Die Schwellen stehen im Tab Einstellungen (Gruppe Export). Ohne Referenz-Clip bleiben alle Stimmen erhalten."
        ),
        "reference_input_label": "Referenz-Stimme (ein oder mehrere Clips nur mit der Zielstimme, zusammen am besten 15–60 s)",
        "oneclick_btn": "⚡ One-Click-Dataset erzeugen",
        "oneclick_log_label": "One-Click-Protokoll",
        "export_split_btn": "Export aller Daten in zwei Ordner (hochwertig / zu prüfen)",
        "export_perfect_btn": "⭐ Perfekten Datensatz exportieren (nur beste Clips, begrenzte Menge)",
        "setting_XTTS_EVAL_PERCENT_label": "XTTS-Export: Eval-Anteil (%) für metadata_eval.csv",
        "setting_XTTS_EVAL_PERCENT_info": "Anteil der Clips, die in metadata_eval.csv statt metadata_train.csv landen (die xtts-finetune-webui nimmt 15 %). Die Aufteilung ist zufällig, aber reproduzierbar.",
        "setting_PRESCREEN_ENABLED_label": "One-Click: Musik-Schnelltest vor UVR (0/1)",
        "setting_PRESCREEN_ENABLED_info": "1 = prüft vorab (Signalanalyse + kurze UVR-Stichprobe), welche Dateien Musik enthalten, und trennt nur diese; die übrigen überspringen UVR (Denoise usw. laufen weiter). Spart bei langen Aufnahmen mit wenig Musik viel Zeit. 0 = jede Datei wird getrennt. Nur One-Click mit UVR. Leise Musik mitten in einer Datei kann übersehen werden.",
        "setting_PRESCREEN_EDGE_S_label": "Schnelltest: Anfang/Ende jeder Datei (Sekunden)",
        "setting_PRESCREEN_EDGE_S_info": "Diese Abschnitte am Anfang und Ende jeder Datei werden immer per UVR-Stichprobe geprüft (dort steht Musik meist).",
        "setting_PRESCREEN_MAX_PROBE_S_label": "Schnelltest: Stichprobe höchstens (Sekunden je Datei)",
        "setting_PRESCREEN_MAX_PROBE_S_info": "Obergrenze der UVR-Stichprobe je Datei (Anfang, Ende und verdächtige Stellen zusammen).",
        "setting_PRESCREEN_MIN_DYN_DB_label": "Schnelltest: Misstrauen (dB Pegelabstand)",
        "setting_PRESCREEN_MIN_DYN_DB_info": "Sprache hat Pausen. Hat ein 4-s-Fenster weniger Abstand zwischen laut und leise als dieser Wert, ist es verdächtig und kommt in die Stichprobe. Größer = misstrauischer (mehr Stichprobe, sicherer).",
        "setting_PRESCREEN_MIN_WINDOWS_label": "Schnelltest: Fenster mit Musik für „Musik gefunden“",
        "setting_PRESCREEN_MIN_WINDOWS_info": "So viele 0,5-s-Fenster mit Musik in der Stichprobe lösen die volle Trennung der Datei aus.",
        "setting_PRESCREEN_FULL_FRAC_label": "Schnelltest: ab diesem Anteil gleich ganz trennen",
        "setting_PRESCREEN_FULL_FRAC_info": "Ist mehr als dieser Anteil der Datei verdächtig oder müsste in die Stichprobe, wird gleich die ganze Datei getrennt.",
        "setting_PERFECT_XTTS_MIN_label": "Perfekter Datensatz: XTTS-Menge (Minuten, 0 = unbegrenzt)",
        "setting_PERFECT_XTTS_MIN_info": "Nur Clips der Klasse „hochwertig“, die besten bis zu dieser Gesamtlänge (Rangwert aus Round-Trip und NISQA, gleichmäßig über die Quelldateien verteilt). Für XTTS-Feintraining sind 1–3 h gut.",
        "setting_PERFECT_RVC_MIN_label": "Perfekter Datensatz: RVC-Menge (Minuten, 0 = unbegrenzt)",
        "setting_PERFECT_RVC_MIN_info": "Wie XTTS, aber kleiner; die RVC-Auswahl ist eine Teilmenge (die besten) der XTTS-Auswahl. 30–60 min reichen meist.",
        "setting_ONECLICK_EXPORT_MODE_label": "One-Click-Export (0 = perfekter Datensatz, 1 = alle Daten in zwei Ordnern)",
        "setting_ONECLICK_EXPORT_MODE_info": "0: One-Click exportiert nur die besten Clips in begrenzter Menge (XTTS/RVC). 1: wie bisher alle Clips, aufgeteilt in hochwertig/ und zu_pruefen/.",
        "setting_ONECLICK_GOOD_MIN_SCORE_label": "One-Click: Round-Trip-Score für „hochwertig“",
        "setting_ONECLICK_GOOD_MIN_SCORE_info": "Clips mit mindestens diesem Round-Trip-Score kommen in den Ordner „hochwertig“, alle anderen nach „zu_pruefen“.",
        "setting_ONECLICK_MUSIC_TO_REVIEW_label": "One-Click: Clips mit ♪ immer prüfen (1 = ja)",
        "setting_ONECLICK_MUSIC_TO_REVIEW_info": "1 = Clips, die im Original Musik hatten, kommen immer nach „zu_pruefen“, auch bei gutem Score.",
        "setting_ONECLICK_RECLIP_label": "One-Click: Mangelhafte Clips automatisch neu schneiden (1 = ja)",
        "setting_ONECLICK_RECLIP_info": "1 = nach der Round-Trip-Prüfung läuft der automatische Neu-Zuschnitt (wie der Knopf in Tab 4).",
        "nav_back": "← Zurück",
        "nav_next": "Weiter →",
        "step_pausefill": "Pausen säubern (Musikreste durch Raumton ersetzen)",
        "demucs_btn": "Audio bereinigen",
        "processed_table_label": "Bereinigte Dateien (data/processed)",
        "tab2b_title": "2b. Sprecher wählen",
        "tab2b_desc": (
            "Optional, aber empfohlen bei Aufnahmen mit mehreren Stimmen (Interviews, Nachrichten mit zwei Sprechern, "
            "Zwischenrufe). Das Programm teilt die bereinigte Aufnahme in kurze Fenster, bildet pro Fenster einen "
            "Stimm-Fingerabdruck (ECAPA, speechbrain) und gruppiert ähnliche Stimmen. Hör dir je Gruppe die Beispiele an "
            "und hake an, welche Gruppe(n) die **Zielstimme** sind. Alles andere gilt als „fremd“ und wird in Tab 3 nicht "
            "in Clips geschnitten (Wörter dort entfallen, Clips enden davor bzw. beginnen danach).\n\n"
            "Die einmal gewählte Zielstimme wird gemerkt und **automatisch auf alle weiteren Dateien angewendet**: ALLE anderen Stimmen werden entfernt, auch solche, die nur in späteren Dateien vorkommen (Knopf unten oder automatisch beim Segmentieren/Export). Ohne gemerkte Zielstimme ändert sich in Tab 3 nichts. Beim ersten Gebrauch wird das Stimm-Modell (~80 MB) "
            "nach `models/` geladen. Sprecherwechsel werden auf etwa eine halbe Sekunde genau gefunden und an die "
            "Mitte der nächsten echten Pause gelegt. Zu viele Gruppen sind unkritisch (mehrere Haken setzen); sind zwei "
            "Sprecher in einer Gruppe vermischt, den Einstellungswert „Gruppierung: Abstand“ verkleinern."
        ),
        "speaker_file_label": "Datei",
        "speaker_analyze_btn": "Stimmen analysieren",
        "speaker_apply_btn": "Auswahl übernehmen",
        "speaker_group_title": "**Stimme {n}** — {dur} s Sprache{sim}",
        "speaker_sim": " — Ähnlichkeit zur gemerkten Zielstimme: {sim}",
        "speaker_target_cb": "Das ist die Zielstimme",
        "speaker_foreign_label": "Fremde Abschnitte (werden in Tab 3 nicht geschnitten)",
        "speaker_col_start": "Start (s)",
        "speaker_col_end": "Ende (s)",
        "speaker_no_files": "Keine bereinigten Dateien vorhanden (Tab 2).",
        "speaker_no_analysis": "Für diese Datei gibt es noch keine Analyse — erst „Stimmen analysieren“.",
        "speaker_error": "Fehler bei der Stimm-Analyse: {err}",
        "speaker_single": "Nur eine Stimme gefunden — es gibt nichts auszuwählen, Tab 3 arbeitet unverändert.",
        "speaker_applied": "Übernommen: {summary}",
        "speaker_next_hint": "Bitte die Beispiele anhören, die Zielstimme(n) anhaken und „Auswahl übernehmen“ klicken.",
        "speaker_auto_btn": "Alle übrigen Dateien automatisch nach der Zielstimme bereinigen",
        "speaker_auto_no_target": "Noch keine Zielstimme gemerkt: bei EINER Datei die Zielstimme anhaken und „Auswahl übernehmen“ klicken, danach geht es automatisch für alle anderen.",
        "speaker_auto_line": "{file}: Zielgruppe(n) {target}, fremd {n} Abschnitt(e) / {sec} s",
        "speaker_auto_none": "{file}: ⚠ keine Gruppe passt zur Zielstimme (beste Ähnlichkeit {best}) — ganze Datei gilt als fremd",
        "speaker_auto_error": "{file}: ✗ Fehler: {err}",
        "speaker_auto_done": "Fertig: {n} Datei(en) automatisch bearbeitet, {kept} manuell bestätigte unverändert. Details und Ähnlichkeitswerte stehen im Log.",
        "speaker_pick_none": "Bitte mindestens eine Gruppe als Zielstimme anhaken.",
        "tab3_title": "3. Segmentierung + Transkription",
        "tab3_desc": (
            "Führt Silero-VAD-Segmentierung und whisperX-Transkription in einem "
            "Schritt aus. Clip-Grenzen werden automatisch auf Wortgrenzen "
            "eingerastet, damit keine Wörter abgeschnitten werden. "
            "Verarbeitet alle Dateien aus `data/processed`. Im Anschluss werden "
            "automatisch alle Clips per NISQA bewertet (kein separater Klick in "
            "Tab 4 mehr nötig); die Review-Tabelle wird danach automatisch geladen. "
            "**Round-Trip prüfen** startet die Round-Trip-Prüfung direkt von hier "
            "und lädt das Ergebnis ebenfalls in den **Review-Tab**, in dem du die Clips "
            "siehst und bearbeitest."
        ),
        "device_choice_label": "Gerät für whisperX/VAD",
        "segment_btn": "Segmentieren & Transkribieren",
        "tab4_title": "4. Review",
        "tab4_desc": (
            "Alle Clips in einer Tabelle. Transkription direkt anklicken und "
            "bearbeiten. Auf **▶** klicken lädt den Clip in den Player oben, "
            "zum Vergleich von Audio und Text. Der Player ist bearbeitbar: "
            "Trimm-Griffe an den Rändern der Wellenform ziehen, bestätigen, "
            "dann **✂️ Zuschnitt übernehmen** klicken, um die Clip-Grenzen "
            "direkt zu korrigieren. "
            "**NISQA bewerten** ruft den separaten NISQA-Server auf "
            "(MOS 1-5, rot bei < {nisqa_threshold}). **Alle Clips neu bewerten (Round-Trip)** "
            "transkribiert jeden Clip unabhängig neu und vergleicht das "
            "Ergebnis mit dem zugewiesenen Text (0-1, rot bei < {asr_threshold}) "
            "— deckt zuverlässiger als ein reiner Konfidenzwert auf, wenn ein "
            "Nachbarwort oder eine Pause mit ins Audio gerutscht ist. "
            "**Mangelhafte Clips automatisch neu schneiden** (erst NACH einem "
            "Round-Trip-Durchlauf sinnvoll) versucht für alle rot markierten "
            "Clips automatisch einen besseren Zuschnitt aus der Quelldatei — "
            "bringt das keine Verbesserung, bleibt der Clip unverändert und "
            "weiterhin markiert, für die manuelle Kontrolle per Trimm-Tool. "
            "Häkchen bei **Löschen** setzen und **Änderungen speichern** "
            "klicken, um Clips endgültig zu entfernen (inkl. WAV-Datei) — "
            "alles, was danach noch in der Tabelle steht, landet im Export."
        ),
        "review_refresh_btn": "🔄 Neu laden",
        "nisqa_score_btn": "🎯 Alle Clips neu bewerten (NISQA)",
        "roundtrip_btn": "🔁 Rote und geänderte Clips neu bewerten (Round-Trip)",
        "roundtrip_tab3_btn": "Round-Trip prüfen",
        "reclip_btn": "🔧 Mangelhafte Clips automatisch neu schneiden",
        "review_save_btn": "💾 Änderungen speichern",
        "trim_apply_btn": "✂️ Zuschnitt übernehmen",
        "trim_status_none": "Kein Clip ausgewählt oder keine Änderung im Player.",
        "trim_status_saved": "'{filename}' aktualisiert (neue Länge: {duration}s).",
        "asr_suggestion_label": "Round-Trip-Text (was die Neu-Transkription gehört hat)",
        "asr_suggestion_none": "(Für diesen Clip liegt noch kein Round-Trip-Text vor — Round-Trip erneut ausführen.)",
        "asr_apply_btn": "📝 Round-Trip-Text ins Transkript übernehmen",
        "asr_apply_none": "Kein Clip ausgewählt oder kein Round-Trip-Text vorhanden.",
        "asr_apply_done": "Round-Trip-Text in Zeile {nr} übernommen — zum Speichern „Änderungen speichern“ klicken.",
        "review_col_nr": "#",
        "review_col_source": "Quelldatei",
        "review_col_transcript": "Transkription",
        "review_col_play": "▶",
        "review_audio_label": "Ausgewählter Clip",
        "review_col_nisqa": "NISQA",
        "review_col_whisper": "Round-Trip",
        "review_col_delete": "Löschen",
        "review_col_delete_icon": "🗑️",
        "review_col_class": "+/-",
        "review_filter_label": "Anzeige-Filter",
        "review_filter_all": "Alle Clips",
        "review_filter_bad": "Nur mangelhafte (rot)",
        "review_filter_suspicious": "Nur auffällige (rot oder noch nicht bewertet)",
        "review_filter_status": "Angezeigt: {shown} von {total} Clips.",
        "tab5_title": "5. Export",
        "tab5_desc": (
            "Legt einen **dauerhaften Ordner** `output/<Sprecher>_<Datum>_<Zeit>/` an "
            "(wird nie automatisch gelöscht) mit:\n"
            "- **ungeschnitten/**: bereinigte, ungeschnittene Version nur mit der Zielstimme "
            "(eine WAV pro Quelldatei, fremde Sprecher entfernt — setzt die bestätigte Sprecher-Auswahl aus Tab 2b voraus)\n"
            "- **RVC/**: die Clips als WAV ({rvc} Hz), kein Text nötig\n"
            "- **XTTS/**: LJSpeech-Struktur (`wavs/` + `metadata.csv`, {xtts} Hz)\n\n"
            "Alle Clips werden dabei einheitlich auf **{lufs} LUFS** normalisiert "
            "(mit Peak-Limiting gegen Clipping), damit das Training nicht versehentlich "
            "Lautstärke-Schwankungen mitlernt.\n\n"
            "Clips ohne Text (z.B. nach dem Löschen des Transkripts im Review) "
            "werden nur für RVC exportiert, nicht für XTTS.\n\n"
            "**Export in zwei Ordner** teilt die Clips in `hochwertig/` und `zu_pruefen/` "
            "(Schwellen in den Einstellungen, Gruppe Export) — das ist der Export des One-Click-Ablaufs aus Tab 1."
        ),
        "export_btn": "Export aller Daten",

        "dataset_summary_title": "📊 Dataset-Überblick",
        "dataset_summary_refresh_btn": "🔄 Überblick aktualisieren",
        "dataset_summary_empty": "Noch keine Clips vorhanden — erst Tab 3 (und optional Tab 4) durchlaufen.",
        "dataset_summary_text": (
            "**{count} Clips**, Gesamtdauer **{hms}** (h:mm:ss). "
            "Clip-Länge: Ø {avg}s (min {min}s, max {max}s). NISQA-Ø: {nisqa}."
        ),
        "dataset_summary_nisqa_none": "noch nicht bewertet",
        "dataset_summary_chart_x": "Clip-Länge",
        "dataset_summary_chart_y": "Anzahl",
        "dataset_summary_chart_label": "Verteilung der Clip-Längen",
        "speaker_name_label": "Sprecher-Name (optional)",
        "speaker_name_placeholder": "z.B. max-mustermann — wird im Namen des Export-Ordners verwendet",

        "tab_settings_title": "⚙️ Einstellungen",
        "settings_desc": (
            "Workflow-Parameter, die das Ergebnis beeinflussen — hier direkt "
            "anpassbar, ohne Code anzufassen. Wirkt sofort beim nächsten "
            "Durchlauf des jeweiligen Tabs, kein Neustart nötig. Rein "
            "Technisches (Server-Ports, Pfade, Samplerate) bleibt bewusst "
            "in `config.py`."
        ),
        "settings_group_general": "Allgemein",
        "settings_group_data": "Daten: Snapshots & Zurücksetzen",
        "big_reset_desc": "**Neu anfangen**: beginnt einen neuen, leeren Lauf (der bisherige bleibt in `data/runs` erhalten, siehe Einstellungen) und setzt die Oberfläche komplett zurück (alle Felder, Player, Sprechername). Danach geht es mit Tab 1 weiter.",
        "big_reset_btn": "🔄 Reset und Neustart",
        "big_reset_ask": "**Vorher einen Snapshot des aktuellen Stands erstellen?** (Snapshots lassen sich in den Einstellungen wiederherstellen.)",
        "big_reset_yes_btn": "📸 Snapshot erstellen, dann zurücksetzen",
        "big_reset_no_btn": "Ohne Snapshot zurücksetzen",
        "big_reset_cancel_btn": "Abbrechen",
        "setting_CLEAN_ON_EXIT_label": "Beim Beenden den aktiven Lauf löschen (0/1/2)",
        "setting_CLEAN_ON_EXIT_info": "0 = Lauf bleibt erhalten und ist beim nächsten Start wieder da. 1 = Lauf wird beim Beenden (Strg+C, Terminal schließen, Knopf „Beenden“) gelöscht, die GUI ist beim nächsten Start sauber. 2 = nur löschen, wenn er gesichert ist (Snapshot oder Export nach der letzten Änderung) oder leer — sonst bleibt er erhalten (sicher gegen versehentliches Strg+C). Ältere Läufe, Snapshots, output/ und Einstellungen werden nie gelöscht.",
        "exit_desc": "**Beenden**: schließt die GUI und alle Hilfs-Server. Je nach Einstellung „Beim Beenden den aktiven Lauf löschen“ wird der aktive Lauf dabei gelöscht, sodass die GUI beim nächsten Start sauber ist. Ist der Stand noch nicht gesichert (Snapshot oder Export), wird vorher nachgefragt.",
        "exit_btn": "⏻ Beenden",
        "exit_ask": "**Der aktuelle Stand ist noch nicht gesichert** (weder Snapshot noch Export nach der letzten Änderung). Vor dem Beenden einen Snapshot erstellen? Ohne Snapshot wird der aktive Lauf endgültig gelöscht.",
        "exit_yes_btn": "📸 Snapshot erstellen, dann beenden",
        "exit_no_btn": "Ohne Snapshot beenden (Lauf löschen)",
        "exit_cancel_btn": "Abbrechen",
        "exit_bye_delete": "**Wird beendet … der aktive Lauf wird gelöscht.** Dieses Browser-Fenster kann geschlossen werden.",
        "exit_bye_keep": "**Wird beendet … der aktive Lauf bleibt erhalten.** Dieses Browser-Fenster kann geschlossen werden.",
        "settings_group_runs": "Läufe (data/runs)",
        "runs_desc": "Jeder Durchgang liegt in einem eigenen Ordner `data/runs/<Datum_Zeit>/`. **Reset** legt einen neuen, leeren Lauf an; der bisherige bleibt als automatischer Snapshot erhalten (Anzahl: Einstellung „Behaltene ältere Läufe“). Hier kannst du einen älteren Lauf wieder aktivieren oder löschen. Beim Beenden der GUI wird nichts mehr gelöscht — der Lauf ist beim nächsten Start wieder da.",
        "runs_dropdown_label": "Läufe",
        "run_switch_btn": "⏪ Aktivieren",
        "run_delete_btn": "🗑️ Löschen",
        "run_log_label": "Lauf-Log",
        "setting_RUNS_KEEP_label": "Behaltene ältere Läufe",
        "setting_RUNS_KEEP_info": "Wie viele ältere Läufe (data/runs) nach einem Reset oder beim Start aufbewahrt werden; ältere werden gelöscht. 0 = alter Lauf wird sofort gelöscht (wie das frühere Zurücksetzen). Achtung: jeder Lauf belegt so viel Platz wie seine Audiodateien.",
        "settings_group_segmentation": "Segmentierung (Tab 3)",
        "settings_group_music": "Audio bereinigen (Tab 2)",
        "settings_group_quality": "Qualitäts-Schwellwerte (Tab 4)",
        "settings_group_export": "Export (Tab 5)",
        "settings_save_btn": "💾 Speichern",
        "settings_reset_btn": "↺ Auf Werkseinstellungen zurücksetzen",
        "settings_status_saved": "Gespeichert — wirkt ab dem nächsten Durchlauf.",
        "settings_status_reset": "Auf Werkseinstellungen zurückgesetzt.",

        "setting_MIN_CLIP_DURATION_S_label": "Mindest-Clip-Länge (s)",
        "setting_MIN_CLIP_DURATION_S_info": "Kürzere Abschnitte werden mit dem vorherigen Clip zusammengelegt oder verworfen.",
        "setting_MAX_CLIP_DURATION_S_label": "Maximale Clip-Länge (s)",
        "setting_MAX_CLIP_DURATION_S_info": "Clips werden spätestens hier hart getrennt (nie mitten im Wort). XTTS-v2-Training verwirft Clips ab ca. 11,6 s — 11 s plus Polster bleibt knapp darunter.",
        "setting_MIN_SILENCE_GAP_S_label": "Mindest-Sprechpause (s)",
        "setting_MIN_SILENCE_GAP_S_info": "Ab dieser Pausenlänge zwischen zwei Wörtern wird zusätzlich zu Satzenden/Kommas getrennt.",
        "setting_SILERO_VAD_THRESHOLD_label": "VAD-Sprach-Schwelle",
        "setting_SILERO_VAD_THRESHOLD_info": "Ab welcher Sprach-Wahrscheinlichkeit (0-1) ein Abschnitt als Sprache gilt.",
        "setting_WORD_BOUNDARY_PAD_S_label": "Wortrand-Polster (s)",
        "setting_WORD_BOUNDARY_PAD_S_info": "Sicherheitsabstand vor dem ersten/nach dem letzten Wort eines Clips, gegen abgeschnittene Wortanfänge/-enden. Wirkt nur an echten Pausen und Datei-Rändern; zwischen pausenlos aneinandergrenzenden Wörtern gibt es stattdessen einen gemeinsamen Schnittpunkt.",
        "setting_ENERGY_SNAP_RADIUS_S_label": "Energie-Snap-Radius (s)",
        "setting_ENERGY_SNAP_RADIUS_S_info": "Suchradius um eine pausenlose Wortnaht für den gemeinsamen Schnittpunkt: geschnitten wird an der leisesten Stelle im Audio (nie tiefer als ein halbes Wort in ein Nachbarwort hinein). 0 = exakt in der Mitte der Naht schneiden.",
        "setting_BOUNDARY_EXTEND_MAX_S_label": "Max. Schnitt-Verschiebung bis Stille (s)",
        "setting_BOUNDARY_EXTEND_MAX_S_info": "Liegt ein Schnitt an einer Pause oder am Datei-Rand noch mitten in Sprache (whisperX-Zeitmarke zu spät/früh), wird er bis zur ersten stillen Stelle verschoben — höchstens so weit. 0 = abgeschaltet.",
        "setting_COMMA_SPLIT_MIN_GAP_S_label": "Komma trennt ab Pause (s)",
        "setting_COMMA_SPLIT_MIN_GAP_S_info": "Ein Komma trennt Clips nur, wenn danach mindestens diese Pause folgt (beim schnellen Vorlesen wird an Kommas oft nicht pausiert). Zu lange Sätze werden bei Bedarf trotzdem an einem Komma geteilt. 0 = jedes Komma trennt (Verhalten vor 0.24.0).",
        "setting_JUNCTION_START_LEAD_S_label": "Schnitt-Vorlauf an Wortnähten (s)",
        "setting_JUNCTION_START_LEAD_S_info": "whisperX meldet Wortanfänge an pausenlosen Nähten oft zu spät. Der gemeinsame Schnittpunkt wird deshalb nur bis so viel VOR dem gemeldeten Anfang des Folgeworts gesucht. Größer = Schnitt früher (weniger Reste des Folgeworts am Clip-Ende, dafür Risiko, das Ende des vorigen Worts anzuschneiden).",
        "setting_PAUSE_MIN_S_label": "Mindestlänge einer echten Pause (s)",
        "setting_PAUSE_MIN_S_info": "Ab dieser Länge gilt ein leiser Abschnitt im Audio (unter Sprachpegel − 25 dB) als echte Pause. Clip-Grenzen werden bevorzugt dort gesetzt, nicht an den (verspäteten) whisperX-Lücken. Kurze Einbrüche mitten im Wort (Verschlusslaute) bleiben darunter.",
        "setting_START_EXTEND_MAX_S_label": "Max. Rückzug des Clip-Anfangs (s)",
        "setting_START_EXTEND_MAX_S_info": "whisperX meldet Satzanfänge oft deutlich zu spät. Der Clip-Anfang wird bis zum Ende der davorliegenden echten Pause zurückgezogen — höchstens so weit. Wird keine echte Pause gefunden, bleibt er unverändert. 0 = abgeschaltet.",
        "setting_BREATH_REDUCE_DB_label": "Atemzüge absenken (dB)",
        "setting_BREATH_REDUCE_DB_info": "Atemzüge werden mit Respiro-en erkannt (Klangmerkmale, nicht Lautstärke) und um so viele dB abgesenkt. Wirkt in Tab 2 und beim Zuschnitt in Tab 3 (auch auf schon bearbeitete Dateien). Sprache und Zeitachse bleiben unverändert. 0 = aus; Richtwert 20 dB, bitte abhören.",
        "setting_BREATH_ROOMTONE_label": "Atem durch Raumton ersetzen (0/1)",
        "setting_BREATH_ROOMTONE_info": "1 = statt Absenken wird echter Raumton aus den leisesten atemfreien Pausen derselben Aufnahme eingesetzt (klingt natürlicher, wenn die Pausen sonst „leer“ wären). Ohne brauchbaren Raumton wird abgesenkt. Braucht BREATH_REDUCE_DB > 0.",
        "setting_BREATH_DETECT_THRESHOLD_label": "Atem-Erkennungsschwelle",
        "setting_BREATH_DETECT_THRESHOLD_info": "Respiro-Schwelle. Kleiner = empfindlicher (findet leise Atemzüge, mehr Fehltreffer), größer = strenger. 1.0 = Atemerkennung aus. Auch in der Segmentierung aktiv: erkannte Atemzüge zählen dort nie als Sprache.",
        "setting_BREATH_MIN_S_label": "Atem: Mindestlänge (s)",
        "setting_BREATH_MIN_S_info": "Kürzere Atem-Treffer werden ignoriert.",
        "settings_group_speaker": "Sprecher-Auswahl (Tab 2b)",
        "setting_SPEAKER_WINDOW_S_label": "Sprecher: Fensterlänge (s)",
        "setting_SPEAKER_WINDOW_S_info": "Länge der Analyse-Fenster. Kürzer = feiner bei Sprecherwechseln, aber unsichere Fingerabdrücke.",
        "setting_SPEAKER_HOP_S_label": "Sprecher: Schritt (s)",
        "setting_SPEAKER_HOP_S_info": "Abstand der Fenster; bestimmt die zeitliche Genauigkeit der Sprecherwechsel (vor dem Einrasten auf die leiseste Stelle).",
        "setting_SPEAKER_CLUSTER_DIST_label": "Gruppierung: Abstand",
        "setting_SPEAKER_CLUSTER_DIST_info": "Kosinus-Abstand, ab dem zwei Stimmen als verschieden gelten. Kleiner = mehr Gruppen (zu fein: mehrere Haken setzen), größer = weniger (zu grob: zwei Sprecher in einer Gruppe).",
        "setting_SPEAKER_TARGET_MIN_SIM_label": "Zielstimme: Mindest-Ähnlichkeit",
        "setting_SPEAKER_TARGET_MIN_SIM_info": "Ähnlichkeit (Kosinus, 0-1) einer Stimm-Gruppe zur gemerkten Zielstimme, ab der sie als Zielstimme gilt; ALLES andere wird entfernt. Höher = strenger (mehr Material fliegt raus), niedriger = großzügiger (fremde Stimmen könnten bleiben). Das Log zeigt je Datei die gemessenen Werte (\u201e[speaker] AUTO ...\u201c).",
        "setting_SPEAKER_WINDOW_MIN_SIM_label": "Zielstimme: Mindest-Ähnlichkeit pro Fenster",
        "setting_SPEAKER_WINDOW_MIN_SIM_info": "Zweite Prüfung innerhalb der Zielgruppe: Einzelne Abschnitte (Fenster, über 5 Fenster geglättet), die der Zielstimme weniger ähneln als dieser Wert, werden zusätzlich entfernt (fängt fremde Stimmen, die mit in die Zielgruppe gerutscht sind). 0 = aus. Höher = strenger. Das Log zeigt die Werte der Zielfenster (5%-Wert/Median).",
        "setting_SPEAKER_AUTO_APPLY_label": "Zielstimme automatisch auf alle Dateien anwenden (1/0)",
        "setting_SPEAKER_AUTO_APPLY_info": "1 = Dateien ohne bestätigte Auswahl werden in Tab 3 und beim Export automatisch nach der gemerkten Zielstimme bereinigt (alle anderen Stimmen entfernt). 0 = nur bestätigte Dateien.",
        "setting_SPEAKER_WINDOW_SELF_label": "Fenster-Prüfung gegen eigenen Fingerabdruck der Datei (1/0)",
        "setting_SPEAKER_WINDOW_SELF_info": "1 = die Fenster-Prüfung vergleicht mit dem Fingerabdruck der gewählten Zielgruppe der Datei selbst (viele Minuten Material) statt mit dem kurzen Referenz-Clip. 0 = wie bis 0.32.0 (Referenz-Clip).",
        "setting_CLIPCHECK_ENABLED_label": "Sprecher-Feinprüfung der Clips (1 = an)",
        "setting_CLIPCHECK_ENABLED_info": "Nach Tab 3 und nach dem Neu-Zuschnitt werden kurze Fenster jedes Clips mit der Zielstimme verglichen. Clips mit Fremdstimme (Einwurf, Brummen am Rand) bekommen in Tab 4 ein 👤 (A = Anfang, E = Ende, M = mitten, ! = ganzer Clip). 0 = aus.",
        "setting_CLIPCHECK_TRIM_label": "Fremdstimme am Clip-Rand beim Neu-Zuschnitt herausschneiden (1 = ja)",
        "setting_CLIPCHECK_TRIM_info": "1 = „Mangelhafte Clips automatisch neu schneiden“ kürzt markierte Clips am Rand (nur wenn höchstens die „max. Kürzung“ wegfällt und genug übrig bleibt) und passt den Text an. 0 = nur markieren (Standard, bis die Erkennung kalibriert ist).",
        "setting_CLIPCHECK_EMBED_label": "Clip-Prüfung: Stimm-Einbettung verwenden (1 = ja)",
        "setting_CLIPCHECK_EMBED_info": "Zusätzlich zur Tonhöhen-Prüfung kurze Fenster per Stimm-Modell mit der Zielstimme vergleichen. Bei kurzen Fenstern ungenau (viele Fehlalarme) — Standard 0.",
        "setting_CLIPPITCH_ENABLED_label": "Clip-Prüfung: Tonhöhe/Pegel verwenden (1 = ja)",
        "setting_CLIPPITCH_ENABLED_info": "Erkennt Fremdstimmen an einem deutlich anderen Grundton (z. B. Mann ~100 Hz in einer Frauenstimme ~200 Hz), auch bei kurzen, leisen Einwürfen. Hilft nur bei verschieden hohen Stimmen.",
        "setting_CLIPPITCH_SEMITONES_label": "Tonhöhen-Prüfung: Abstand in Halbtönen",
        "setting_CLIPPITCH_SEMITONES_info": "Ab so vielen Halbtönen Abstand zum Referenz-Grundton der Datei gilt ein stimmhafter Abschnitt als fremd (12 = eine Oktave). Kleiner = empfindlicher, aber mehr Fehlalarme bei lebhafter Betonung.",
        "setting_CLIPPITCH_UP_SEMITONES_label": "Tonhöhen-Prüfung: Abstand nach oben (Halbtöne)",
        "setting_CLIPPITCH_UP_SEMITONES_info": "Gilt bei Zielstimmen ab 160 Hz: höhere Abschnitte gelten erst ab diesem Abstand als fremd (die Zielstimme selbst geht bei Ausrufen oft weit nach oben). Bei tiefen Zielstimmen gilt der normale Abstand.",
        "setting_CLIPPITCH_MIN_REL_DB_label": "Tonhöhen-Prüfung: Mindestpegel relativ zur Zielstimme (dB)",
        "setting_CLIPPITCH_MIN_REL_DB_info": "Abweichende Abschnitte, die mehr als so viele dB leiser sind als die Zielstimme, werden ignoriert (praktisch unhörbar, Whisper schreibt sie nicht mit).",
        "setting_CLIPPITCH_MIN_S_label": "Tonhöhen-Prüfung: Mindestlänge des Abschnitts (s)",
        "setting_CLIPPITCH_MIN_S_info": "Kürzere abweichende Abschnitte werden ignoriert (Knarrstimme, Schätzfehler).",
        "setting_CLIPPITCH_EDGE_S_label": "Tonhöhen-Prüfung: Randbereich (s)",
        "setting_CLIPPITCH_EDGE_S_info": "Liegt ein Fremd-Abschnitt innerhalb dieser Zeit am Clip-Rand, gilt er als Rand-Einwurf (kann herausgeschnitten werden).",
        "setting_CLIPCHECK_WINDOW_S_label": "Clip-Prüfung: Fensterlänge (s)",
        "setting_CLIPCHECK_WINDOW_S_info": "Kürzer = erwischt kürzere Einwürfe, aber unsicherer pro Fenster.",
        "setting_CLIPCHECK_HOP_S_label": "Clip-Prüfung: Schrittweite (s)",
        "setting_CLIPCHECK_HOP_S_info": "Kleiner = genauere Schnittstelle, aber mehr Rechenzeit.",
        "setting_CLIPCHECK_MIN_SIM_label": "Clip-Prüfung: Mindest-Ähnlichkeit pro Fenster",
        "setting_CLIPCHECK_MIN_SIM_info": "Fenster, die der Zielstimme weniger ähneln als dieser Wert, gelten als Fremdstimme. Höher = strenger (mehr Markierungen). Das Log nennt den kleinsten Wert je markiertem Clip und die Verteilung über alle Clips — daran lässt sich der Wert einstellen.",
        "setting_CLIPCHECK_MIN_SPEECH_label": "Clip-Prüfung: Mindest-Sprachanteil des Fensters",
        "setting_CLIPCHECK_MIN_SPEECH_info": "Fenster, die überwiegend Pause sind, werden nicht bewertet.",
        "setting_CLIPCHECK_MAX_TRIM_S_label": "Clip-Prüfung: max. Kürzung (s)",
        "setting_CLIPCHECK_MAX_TRIM_S_info": "Fällt am Rand mehr weg, wird der Clip nur markiert (nicht gekürzt).",
        "setting_CLIPCHECK_MIN_KEEP_S_label": "Clip-Prüfung: Mindestlänge nach dem Kürzen (s)",
        "setting_CLIPCHECK_MIN_KEEP_S_info": "Bleibt weniger übrig, wird der Clip nur markiert.",
        "review_filter_foreign": "Nur Clips mit Fremdstimme (👤)",
        "clipcheck_btn": "👤 Sprecher der Clips prüfen",
        "setting_SILENCE_TRIM_TOP_DB_label": "Rand-Trim-Schwelle (dB)",
        "setting_SILENCE_TRIM_TOP_DB_info": "Wie viel leiser als der lauteste Punkt im Clip als 'Stille' gilt und an den Rändern abgeschnitten wird.",
        "setting_SILENCE_TRIM_MAX_S_label": "Max. Rand-Trim (s)",
        "setting_SILENCE_TRIM_MAX_S_info": "Obergrenze, wie viel der Rand-Trim pro Seite maximal wegschneiden darf (Schutz gegen verschluckte Wörter). Seit 0.24.0 standardmäßig 0 = kein Trim, weil die Grenzen aus der Audio-Analyse kommen.",
        "setting_FADE_DURATION_S_label": "Fade-in/-out (s)",
        "setting_FADE_DURATION_S_info": "Kurzes Ein-/Ausblenden (Cosinus) an jedem Clip-Rand gegen Klicks. Zu lang dunkelt das erste/letzte Wort ab.",
        "setting_WHISPERX_BATCH_SIZE_label": "whisperX-Batch-Größe",
        "setting_WHISPERX_BATCH_SIZE_info": "Wie viele Audio-Chunks whisperX gleichzeitig verarbeitet. Höher = schneller, aber mehr VRAM-Bedarf. Bei 'CUDA out of memory' hier verkleinern.",
        "setting_RECLIP_MARGIN_S_label": "Neu-Zuschnitt-Suchfenster (s)",
        "setting_RECLIP_MARGIN_S_info": "Wie viel zusätzlicher Kontext beim automatischen Neu-Zuschnitt links/rechts aus der Quelldatei geladen wird (erster Versuch; jeder weitere Versuch verdoppelt/verdreifacht diesen Wert).",
        "setting_RECLIP_MAX_ATTEMPTS_label": "Neu-Zuschnitt-Versuche",
        "setting_RECLIP_MAX_ATTEMPTS_info": "Wie oft mit größer werdendem Suchfenster neu versucht wird, bevor beim automatischen Neu-Zuschnitt aufgegeben wird.",
        "setting_PAUSEFILL_REL_DB_label": 'Pausen säubern: Pause ab (dB unter Sprache)',
        "setting_PAUSEFILL_REL_DB_info": 'Alles, was mindestens so viel dB unter dem Sprechpegel liegt, gilt als Pause (Standard 20).',
        "setting_PAUSEFILL_CLEAN_DB_label": 'Pausen säubern: schon sauber ab (dB)',
        "setting_PAUSEFILL_CLEAN_DB_info": 'Pausen, die mindestens so viel dB unter dem Sprechpegel liegen, sind sauber und bleiben unberührt. Dazwischen (Standard 20-30 dB) wird Raumton eingesetzt.',
        "setting_PAUSEFILL_MIN_PAUSE_S_label": 'Pausen säubern: Mindestlänge (s)',
        "setting_PAUSEFILL_MIN_PAUSE_S_info": 'Kürzere Pausen werden nicht angefasst.',
        "setting_PAUSEFILL_MARGIN_S_label": 'Pausen säubern: Schutzrand (s)',
        "setting_PAUSEFILL_MARGIN_S_info": 'So viel bleibt an beiden Pausenseiten unverändert, damit Wortenden nie beschnitten werden.',
        "setting_SILENCE_SKIP_WINDOW_S_label": "Stille-Analysefenster (s)",
        "setting_SILENCE_SKIP_WINDOW_S_info": "Fenstergröße für die Stille-Vorprüfung vor der Trennung (Tab 2).",
        "setting_SILENCE_SKIP_MIN_DURATION_S_label": "Mindest-Stille zum Überspringen (s)",
        "setting_SILENCE_SKIP_MIN_DURATION_S_info": "Ab dieser Länge wird eine Stille-Passage nicht mehr durch die Trennung geschickt, sondern unverändert übernommen.",
        "setting_SILENCE_SKIP_RMS_THRESHOLD_label": "Stille-Pegel-Schwelle",
        "setting_SILENCE_SKIP_RMS_THRESHOLD_info": "Lautstärke-Schwelle (RMS), unterhalb der ein Zeitfenster als Stille gilt.",
        "setting_SILENCE_SKIP_CROSSFADE_S_label": "Crossfade an Stille-Nahtstellen (s)",
        "setting_SILENCE_SKIP_CROSSFADE_S_info": "Überblendung zwischen übersprungener Stille und Trennungs-Ergebnis, gegen hörbare Klicks.",
        "setting_NISQA_MOS_RED_THRESHOLD_label": "NISQA-Warnschwelle",
        "setting_NISQA_MOS_RED_THRESHOLD_info": "NISQA-Score (1-5), unterhalb dessen ein Clip im Review-Tab rot markiert wird.",
        "setting_CTC_CHECK_ENABLED_label": 'Rand-Check an (1/0)',
        "setting_CTC_CHECK_ENABLED_info": 'Läuft im Round-Trip-Knopf mit: findet Extra-Audio am Clipanfang/-ende, das nicht im Transkript steht (z.B. ein lautes „ARD“, lange Pause, dann der Satz) – per Pegelverlauf und CTC-Dekodierung. Befund = Round-Trip-Score halbiert (rot); „Mangelhafte Clips automatisch neu schneiden“ trimmt es ab.',
        "setting_CTC_EXTRA_SPEECH_REL_DB_label": 'Rand-Check: Stille-Schwelle (dB unter Pegel)',
        "setting_CTC_EXTRA_SPEECH_REL_DB_info": 'Pegel unter (90.-Perzentil des Clips minus dieser Wert) gilt als Stille. Größer = nur sehr leise Stellen zählen als Pause. Erstwert, nicht kalibriert.',
        "setting_CTC_ISLAND_PAUSE_MIN_S_label": 'Rand-Check: Mindestpause hinter Randstück (s)',
        "setting_CTC_ISLAND_PAUSE_MIN_S_info": 'So lang muss die Pause hinter einem kurzen Randstück mindestens sein, damit es als Extra-Audio gilt (z.B. „ARD“ + 0,9 s Stille). Kleiner = empfindlicher.',
        "setting_CTC_ISLAND_MAX_S_label": 'Rand-Check: längstes Randstück (s)',
        "setting_CTC_ISLAND_MAX_S_info": 'Ein Sprachstück am Rand, das kürzer ist als dieser Wert und von einer langen Pause gefolgt wird, gilt als verdächtig (der eigentliche Satz muss mind. doppelt so lang sein).',
        "setting_CTC_EXTRA_CHARS_MIN_label": 'Rand-Check: Mindestzahl Extra-Buchstaben',
        "setting_CTC_EXTRA_CHARS_MIN_info": 'So viele Buchstaben, die die CTC-Dekodierung vor dem ersten bzw. nach dem letzten Transkript-Text hört, gelten als Befund. Kleiner = strenger.',
        "setting_ASR_CONFIDENCE_RED_THRESHOLD_label": "Round-Trip-Warnschwelle",
        "setting_ASR_CONFIDENCE_RED_THRESHOLD_info": "Round-Trip-Score (0-1, 1=perfekte Übereinstimmung mit einer unabhängigen Neu-Transkription), unterhalb dessen ein Clip im Review-Tab rot markiert wird.",
        "setting_TARGET_LUFS_label": "Ziel-Lautstärke (LUFS)",
        "setting_TARGET_LUFS_info": "Einheitliche Lautstärke-Normalisierung beim Export (XTTS + RVC).",
    },
    "en": {
        "app_subtitle": "The perfect audio dataset for XTTS & RVC.",
        "workstandard_line": (
            "Internal working standard: **{sr} Hz**, mono. "
            "Export targets: XTTS ({xtts} Hz), RVC ({rvc} Hz)."
        ),
        "settings_title": "⚙️ Settings",
        "language_label": "Interface language",
        "input_language_label": "Input audio language",
        "settings_snapshot_desc": (
            "**Snapshot**: saves the current `data/` state as a version, independent "
            "of Reset (reset and runs don't touch snapshots). **Restore** completely replaces the current state "
            "with the selected snapshot."
        ),
        "snapshot_label_placeholder": "e.g. 'first_10_chapters'",
        "snapshot_label_label": "Label (optional)",
        "snapshot_create_btn": "📸 Create snapshot",
        "snapshot_dropdown_label": "Existing snapshots",
        "snapshot_restore_btn": "⏪ Restore",
        "snapshot_delete_btn": "🗑️ Delete",
        "snapshot_log_label": "Snapshot log",
        "reset_confirm_label": "Yes, start a new run (previous run is kept according to the setting)",
        "reset_btn": "Reset",
        "reset_log_label": "Reset log",
        "tab1_title": "1. Import",
        "tab1_desc": (
            "Upload the raw recordings — select individually/multiple, or "
            "a whole folder at once. All files get converted to mono + "
            "{sr} Hz and stored as WAV."
        ),
        "file_input_label": "Audio files (multi-select)",
        "folder_input_label": "...or select a whole folder",
        "import_btn": "Import",
        "import_path_btn": "Import folder by path",
        "folder_path_label": "Folder path (import without upload, recommended for many/large files)",
        "folder_path_placeholder": "/mnt/KI/recordings/audiobook",
        "folder_path_info": "Reads all audio files of the folder (including subfolders) straight from disk — no browser upload, no copy to /tmp. Used by “Import folder by path” and by One-Click. Files that are already imported are skipped.",
        "merge_desc": "#### Merge exports\nIf you exported in several runs, this combines the chosen folders from `output/` into **one** dataset with a single `metadata.csv` (XTTS + RVC; for the “two folders” export only `hochwertig/`). The source exports stay untouched.",
        "merge_sel_label": "Export folders (output/)",
        "merge_name_label": "Name of the merged dataset",
        "merge_refresh_btn": "Refresh list",
        "merge_btn": "Merge selected exports",
        "log_label": "Log",
        "raw_table_label": "Imported raw files",
        "file_col": "File",
        "tab2_title": "2. Clean audio",
        "tab2_desc": (
            "Removes music/background noise from all imported raw files — "
            "either via Demucs or via UVR (audio-separator). "
            "Runs much faster on GPU. "
            "(Needs FFmpeg as a system dependency: `sudo apt install ffmpeg`, "
            "if not already installed.)"
        ),
        "engine_label": "Separation engine",
        "engine_opt_demucs": "Demucs (htdemucs_ft, fast)",
        "engine_opt_uvr": "UVR / audio-separator (BS-Roformer, often cleaner)",
        "engine_info": (
            "Demucs is faster and always available (default install). UVR "
            "(Ultimate Vocal Remover, here via the audio-separator package) is "
            "often considered cleaner for vocal separation in the community, "
            "but is more compute-intensive and needs its own separate install: "
            "bash separator_server/install.sh — without it, this option fails "
            "clearly instead of silently falling back."
        ),
        "denoise_checkbox_label": "Additional denoising (DeepFilterNet)",
        "steps_label": "What should be done?",
        "steps_info": "Everything ticked runs in sequence per file. Unticked steps are skipped (e.g. only attenuate breaths on an already clean recording). The breath step uses the values from Settings (default 20 dB); Tab 3 handles breaths independently according to the setting “Attenuate breaths” (0 = off there too).",
        "step_separate": "Remove music/background (separation engine below)",
        "step_denoise": "Remove noise (DeepFilterNet)",
        "step_breath": "Attenuate breaths (Respiro-en)",
        "music_mode_label": "How to handle music",
        "setting_MUSIC_MARK_ABS_DB_label": "Music (♪): at most … dB below speech level",
        "setting_MUSIC_MARK_ABS_DB_info": "In a 0.5 s window the separation engine's non-speech track must be at most this many dB below the speech level, otherwise it is only room noise. Larger = more sensitive.",
        "setting_MUSIC_MARK_FLOOR_DB_label": "Music (♪): at least … dB above quiet floor",
        "setting_MUSIC_MARK_FLOOR_DB_info": "The non-speech track must be this far above its own quiet level in this file. Smaller = more sensitive.",
        "setting_MUSIC_MARK_MIN_FRAC_label": "Music (♪): minimum share of the clip",
        "setting_MUSIC_MARK_MIN_FRAC_info": "A clip counts as 'with music' (♪ in Tab 4; discarded in 'cut out' mode) if at least this share of its windows had music (0.05 = 5 %).",
        "music_mode_opt1": "Remove music (engine separates, speech is kept)",
        "music_mode_opt2": "Cut out music (original without separation, clips with music are discarded)",
        "music_mode_info": "Remove: the separation engine removes the music; clips that had music before get a ♪ in Tab 4. Cut out: the engine only measures where music is; the original is used and clips with music are discarded right in Tab 3. Detection not calibrated yet — see [music] log lines.",
        "review_col_music": "♪ 👤",
        "review_filter_music": "Only clips that had music in the original (♪)",
        "roundtrip_all_btn": "Re-score all clips (also green, unchanged)",
        "music_delete_btn": "🗑 Delete all clips with ♪",
        "oneclick_title": "⚡ One-Click dataset",
        "oneclick_desc": (
            "Turn recordings into **a finished dataset with one click**: upload the recordings above, name the voice, "
            "and upload a **short clip containing only the target voice** (10–60 s, no music, no second voice) as reference. "
            "Everything then runs automatically with the default settings: clean audio (UVR, denoise, clean pauses, breaths) → "
            "keep only the reference voice (Tab 2b is skipped) → segment + transcribe → round-trip → "
            "automatic re-cut → export of the **perfect dataset** (only the best “hochwertig” clips, limited to a sensible amount for XTTS and RVC; "
            "setting `ONECLICK_EXPORT_MODE` = 1 instead: all data into **two folders** `hochwertig/` and `zu_pruefen/`). "
            "Thresholds are in the Settings tab (group Export). Without a reference clip all voices are kept."
        ),
        "reference_input_label": "Reference voice (one or more clips with only the target voice, ideally 15–60 s in total)",
        "oneclick_btn": "⚡ Create one-click dataset",
        "oneclick_log_label": "One-click log",
        "export_split_btn": "Export all data into two folders (high quality / to review)",
        "export_perfect_btn": "⭐ Export perfect dataset (best clips only, limited amount)",
        "setting_XTTS_EVAL_PERCENT_label": "XTTS export: eval share (%) for metadata_eval.csv",
        "setting_XTTS_EVAL_PERCENT_info": "Share of clips written to metadata_eval.csv instead of metadata_train.csv (the xtts-finetune-webui uses 15 %). The split is random but reproducible.",
        "setting_PRESCREEN_ENABLED_label": "One-Click: music quick test before UVR (0/1)",
        "setting_PRESCREEN_ENABLED_info": "1 = first checks (signal analysis + short UVR probe) which files contain music and separates only those; the others skip UVR (denoise etc. still run). Saves a lot of time on long recordings with little music. 0 = every file is separated. One-Click with UVR only. Quiet music in the middle of a file may be missed.",
        "setting_PRESCREEN_EDGE_S_label": "Quick test: start/end of each file (seconds)",
        "setting_PRESCREEN_EDGE_S_info": "These parts at the start and end of every file are always checked by a UVR probe (music is usually there).",
        "setting_PRESCREEN_MAX_PROBE_S_label": "Quick test: probe at most (seconds per file)",
        "setting_PRESCREEN_MAX_PROBE_S_info": "Upper limit of the UVR probe per file (start, end and suspicious spots together).",
        "setting_PRESCREEN_MIN_DYN_DB_label": "Quick test: suspicion (dB level range)",
        "setting_PRESCREEN_MIN_DYN_DB_info": "Speech has pauses. A 4 s window with less range between loud and quiet than this is suspicious and goes into the probe. Larger = more suspicious (bigger probe, safer).",
        "setting_PRESCREEN_MIN_WINDOWS_label": "Quick test: windows with music for “music found”",
        "setting_PRESCREEN_MIN_WINDOWS_info": "This many 0.5 s windows with music in the probe trigger the full separation of the file.",
        "setting_PRESCREEN_FULL_FRAC_label": "Quick test: separate everything above this fraction",
        "setting_PRESCREEN_FULL_FRAC_info": "If more than this fraction of the file is suspicious or would need probing, the whole file is separated right away.",
        "setting_PERFECT_XTTS_MIN_label": "Perfect dataset: XTTS amount (minutes, 0 = unlimited)",
        "setting_PERFECT_XTTS_MIN_info": "Only clips of class “hochwertig”, the best ones up to this total length (rank from round-trip and NISQA, spread evenly over the source files). 1–3 h is good for XTTS fine-tuning.",
        "setting_PERFECT_RVC_MIN_label": "Perfect dataset: RVC amount (minutes, 0 = unlimited)",
        "setting_PERFECT_RVC_MIN_info": "Like XTTS but smaller; the RVC selection is a subset (the best) of the XTTS selection. 30–60 min is usually enough.",
        "setting_ONECLICK_EXPORT_MODE_label": "One-Click export (0 = perfect dataset, 1 = all data in two folders)",
        "setting_ONECLICK_EXPORT_MODE_info": "0: One-Click exports only the best clips in a limited amount (XTTS/RVC). 1: as before, all clips split into hochwertig/ and zu_pruefen/.",
        "setting_ONECLICK_GOOD_MIN_SCORE_label": "One-click: round-trip score for \"high quality\"",
        "setting_ONECLICK_GOOD_MIN_SCORE_info": "Clips with at least this round-trip score go into the \"hochwertig\" folder, all others into \"zu_pruefen\".",
        "setting_ONECLICK_MUSIC_TO_REVIEW_label": "One-click: always review clips with ♪ (1 = yes)",
        "setting_ONECLICK_MUSIC_TO_REVIEW_info": "1 = clips that had music in the original always go to \"zu_pruefen\", even with a good score.",
        "setting_ONECLICK_RECLIP_label": "One-click: automatically re-cut poor clips (1 = yes)",
        "setting_ONECLICK_RECLIP_info": "1 = after the round-trip check the automatic re-cut runs (like the button in Tab 4).",
        "nav_back": "← Back",
        "nav_next": "Next →",
        "step_pausefill": "Clean pauses (replace music residue with room tone)",
        "demucs_btn": "Clean audio",
        "processed_table_label": "Cleaned files (data/processed)",
        "tab2b_title": "2b. Choose speaker",
        "tab2b_desc": (
            "Optional but recommended for recordings with several voices (interviews, two-person news, interjections). "
            "The cleaned recording is split into short windows, each gets a voice fingerprint (ECAPA, speechbrain), and "
            "similar voices are grouped. Listen to the examples of each group and tick which group(s) are the **target "
            "voice**. Everything else counts as \"foreign\" and is not cut into clips in Tab 3 (words there are dropped; "
            "clips end before / start after).\n\n"
            "Without a confirmed selection nothing changes in Tab 3. On first use the voice model (~80 MB) is "
            "downloaded to `models/`. Speaker changes are located to about half a second and moved to the middle of the nearest real pause. Too many groups are harmless (tick several); if two speakers are mixed in one group, lower "
            "the setting \"Grouping: distance\"."
        ),
        "speaker_file_label": "File",
        "speaker_analyze_btn": "Analyze voices",
        "speaker_apply_btn": "Apply selection",
        "speaker_group_title": "**Voice {n}** — {dur} s of speech{sim}",
        "speaker_sim": " — similarity to remembered target voice: {sim}",
        "speaker_target_cb": "This is the target voice",
        "speaker_foreign_label": "Foreign sections (not cut in Tab 3)",
        "speaker_col_start": "Start (s)",
        "speaker_col_end": "End (s)",
        "speaker_no_files": "No cleaned files available (Tab 2).",
        "speaker_no_analysis": "No analysis for this file yet — click \"Analyze voices\" first.",
        "speaker_error": "Voice analysis failed: {err}",
        "speaker_single": "Only one voice found — nothing to select, Tab 3 works unchanged.",
        "speaker_applied": "Applied: {summary}",
        "speaker_next_hint": "Listen to the examples, tick the target voice(s), then click \"Apply selection\".",
        "speaker_auto_btn": "Clean all other files automatically by the target voice",
        "speaker_auto_no_target": "No target voice remembered yet: tick the target voice for ONE file and click \"Apply selection\"; after that this works automatically for all other files.",
        "speaker_auto_line": "{file}: target group(s) {target}, foreign {n} section(s) / {sec} s",
        "speaker_auto_none": "{file}: ⚠ no group matches the target voice (best similarity {best}) — whole file counts as foreign",
        "speaker_auto_error": "{file}: ✗ error: {err}",
        "speaker_auto_done": "Done: {n} file(s) processed automatically, {kept} manually confirmed ones left unchanged. Details and similarity values are in the log.",
        "speaker_pick_none": "Please tick at least one group as the target voice.",
        "tab3_title": "3. Segmentation + Transcription",
        "tab3_desc": (
            "Runs Silero VAD segmentation and whisperX transcription in one "
            "step. Clip boundaries are automatically snapped to word "
            "boundaries so no words get cut off. "
            "Processes all files from `data/processed`. Afterwards all clips "
            "are automatically scored with NISQA (no separate click in Tab 4 "
            "needed anymore); the review table is then loaded automatically. "
            "**Round-trip check** starts the round-trip check right from here "
            "and loads the result into the **Review tab** as well, where you "
            "see and edit the clips."
        ),
        "device_choice_label": "Device for whisperX/VAD",
        "segment_btn": "Segment & Transcribe",
        "tab4_title": "4. Review",
        "tab4_desc": (
            "All clips in one table. Click the transcript to edit it "
            "directly. Click **▶** to load the clip into the player above, "
            "to compare audio and text. The player is editable: drag the "
            "trim handles at the edges of the waveform, confirm, then click "
            "**✂️ Apply trim** to correct the clip boundaries directly. "
            "**Score with NISQA** calls the separate NISQA server "
            "(MOS 1-5, red below {nisqa_threshold}). **Re-score all clips (round-trip)** "
            "re-transcribes each clip independently and compares the result "
            "to the assigned text (0-1, red below {asr_threshold}) — more "
            "reliably catches a neighboring word or pause that slipped into "
            "the audio than a plain confidence value. "
            "**Auto-recut deficient clips** (best used AFTER a round-trip "
            "run) tries to find a better cut from the source file for every "
            "clip flagged red — if that brings no improvement, the clip "
            "stays unchanged and still flagged, for manual review with the "
            "trim tool. Check **Delete** and click **Save changes** to "
            "permanently remove clips (incl. WAV file) — everything still "
            "in the table afterwards goes into the export."
        ),
        "review_refresh_btn": "🔄 Reload",
        "nisqa_score_btn": "🎯 Re-score all clips (NISQA)",
        "roundtrip_btn": "🔁 Re-score red and changed clips (round-trip)",
        "roundtrip_tab3_btn": "Round-trip check",
        "reclip_btn": "🔧 Auto-recut deficient clips",
        "review_save_btn": "💾 Save changes",
        "trim_apply_btn": "✂️ Apply trim",
        "trim_status_none": "No clip selected, or no change in the player.",
        "trim_status_saved": "'{filename}' updated (new length: {duration}s).",
        "asr_suggestion_label": "Round-trip text (what the re-transcription heard)",
        "asr_suggestion_none": "(No round-trip text for this clip yet — run the round-trip check again.)",
        "asr_apply_btn": "📝 Use round-trip text as transcript",
        "asr_apply_none": "No clip selected, or no round-trip text available.",
        "asr_apply_done": "Round-trip text applied to row {nr} — click \"Save changes\" to store it.",
        "review_col_nr": "#",
        "review_col_source": "Source file",
        "review_col_transcript": "Transcript",
        "review_col_play": "▶",
        "review_audio_label": "Selected clip",
        "review_col_nisqa": "NISQA",
        "review_col_whisper": "Round-Trip",
        "review_col_delete": "Delete",
        "review_col_delete_icon": "🗑️",
        "review_col_class": "+/-",
        "review_filter_label": "Display filter",
        "review_filter_all": "All clips",
        "review_filter_bad": "Poor only (red)",
        "review_filter_suspicious": "Suspicious only (red or not yet scored)",
        "review_filter_status": "Showing {shown} of {total} clips.",
        "tab5_title": "5. Export",
        "tab5_desc": (
            "Creates a **permanent folder** `output/<speaker>_<date>_<time>/` "
            "(never deleted automatically) containing:\n"
            "- **ungeschnitten/** (uncut): cleaned, uncut version with the target speaker only "
            "(one WAV per source file, other speakers removed — needs the confirmed speaker selection from Tab 2b)\n"
            "- **RVC/**: the clips as WAV ({rvc} Hz), no text needed\n"
            "- **XTTS/**: LJSpeech structure (`wavs/` + `metadata.csv`, {xtts} Hz)\n\n"
            "All clips get uniformly normalized to **{lufs} LUFS** "
            "(with peak limiting against clipping), so training doesn't "
            "accidentally pick up on loudness variation.\n\n"
            "Clips without text (e.g. after deleting the transcript in Review) "
            "only get exported for RVC, not for XTTS.\n\n"
            "**Export into two folders** splits the clips into `hochwertig/` and `zu_pruefen/` "
            "(thresholds in Settings, group Export) — the same export the one-click run from Tab 1 uses."
        ),
        "export_btn": "Export all data",

        "dataset_summary_title": "📊 Dataset overview",
        "dataset_summary_refresh_btn": "🔄 Refresh overview",
        "dataset_summary_empty": "No clips yet — run Tab 3 (and optionally Tab 4) first.",
        "dataset_summary_text": (
            "**{count} clips**, total duration **{hms}** (h:mm:ss). "
            "Clip length: avg {avg}s (min {min}s, max {max}s). Avg NISQA: {nisqa}."
        ),
        "dataset_summary_nisqa_none": "not scored yet",
        "dataset_summary_chart_x": "Clip length",
        "dataset_summary_chart_y": "Count",
        "dataset_summary_chart_label": "Clip length distribution",
        "speaker_name_label": "Speaker name (optional)",
        "speaker_name_placeholder": "e.g. jane-doe — used in the export folder name",

        "tab_settings_title": "⚙️ Settings",
        "settings_desc": (
            "Workflow parameters that affect the result — adjustable right "
            "here, no need to touch code. Takes effect on the next run of "
            "the relevant tab, no restart needed. Purely technical settings "
            "(server ports, paths, sample rate) deliberately stay in "
            "`config.py`."
        ),
        "settings_group_general": "General",
        "settings_group_data": "Data: snapshots & reset",
        "big_reset_desc": "**Start over**: begins a new, empty run (the previous one stays in `data/runs`, see Settings) and fully resets the interface (all fields, player, speaker name). You then continue with Tab 1.",
        "big_reset_btn": "🔄 Reset and restart",
        "big_reset_ask": "**Create a snapshot of the current state first?** (Snapshots can be restored in the Settings tab.)",
        "big_reset_yes_btn": "📸 Create snapshot, then reset",
        "big_reset_no_btn": "Reset without snapshot",
        "big_reset_cancel_btn": "Cancel",
        "setting_CLEAN_ON_EXIT_label": "Delete the active run on exit (0/1/2)",
        "setting_CLEAN_ON_EXIT_info": "0 = the run is kept and is back at the next start. 1 = the run is deleted on exit (Ctrl+C, closing the terminal, “Quit” button), the GUI is clean at the next start. 2 = delete only if it is saved (snapshot or export after the last change) or empty — otherwise it is kept (safe against accidental Ctrl+C). Older runs, snapshots, output/ and settings are never deleted.",
        "exit_desc": "**Quit**: closes the GUI and all helper servers. Depending on the setting “Delete the active run on exit” the active run is deleted, so the GUI is clean at the next start. If the state is not saved yet (snapshot or export) you are asked first.",
        "exit_btn": "⏻ Quit",
        "exit_ask": "**The current state is not saved yet** (neither a snapshot nor an export after the last change). Create a snapshot before quitting? Without a snapshot the active run is deleted for good.",
        "exit_yes_btn": "📸 Create snapshot, then quit",
        "exit_no_btn": "Quit without snapshot (delete run)",
        "exit_cancel_btn": "Cancel",
        "exit_bye_delete": "**Quitting … the active run is deleted.** You can close this browser window.",
        "exit_bye_keep": "**Quitting … the active run is kept.** You can close this browser window.",
        "settings_group_runs": "Runs (data/runs)",
        "runs_desc": "Every pass lives in its own folder `data/runs/<date_time>/`. **Reset** starts a new, empty run; the previous one is kept as an automatic snapshot (how many: setting “Older runs to keep”). Here you can re-activate or delete an older run. Closing the GUI no longer deletes anything — the run is still there at the next start.",
        "runs_dropdown_label": "Runs",
        "run_switch_btn": "⏪ Activate",
        "run_delete_btn": "🗑️ Delete",
        "run_log_label": "Run log",
        "setting_RUNS_KEEP_label": "Older runs to keep",
        "setting_RUNS_KEEP_info": "How many older runs (data/runs) are kept after a reset or at start; older ones are deleted. 0 = the old run is deleted immediately (like the former reset). Note: each run takes as much space as its audio files.",
        "settings_group_segmentation": "Segmentation (Tab 3)",
        "settings_group_music": "Clean audio (Tab 2)",
        "settings_group_quality": "Quality thresholds (Tab 4)",
        "settings_group_export": "Export (Tab 5)",
        "settings_save_btn": "💾 Save",
        "settings_reset_btn": "↺ Reset to defaults",
        "settings_status_saved": "Saved — takes effect on the next run.",
        "settings_status_reset": "Reset to defaults.",

        "setting_MIN_CLIP_DURATION_S_label": "Minimum clip length (s)",
        "setting_MIN_CLIP_DURATION_S_info": "Shorter sections get merged into the previous clip or dropped.",
        "setting_MAX_CLIP_DURATION_S_label": "Maximum clip length (s)",
        "setting_MAX_CLIP_DURATION_S_info": "Clips are hard-cut here at the latest (never mid-word). XTTS-v2 training discards clips from about 11.6 s — 11 s plus padding stays just below.",
        "setting_MIN_SILENCE_GAP_S_label": "Minimum speech pause (s)",
        "setting_MIN_SILENCE_GAP_S_info": "A pause between two words at least this long is used as a cut point, in addition to sentence ends/commas.",
        "setting_SILERO_VAD_THRESHOLD_label": "VAD speech threshold",
        "setting_SILERO_VAD_THRESHOLD_info": "Speech probability (0-1) above which a section counts as speech.",
        "setting_WORD_BOUNDARY_PAD_S_label": "Word boundary padding (s)",
        "setting_WORD_BOUNDARY_PAD_S_info": "Safety margin before the first/after the last word of a clip, against clipped word starts/ends. Only applies at real pauses and file edges; between words that directly adjoin, one shared cut point is used instead.",
        "setting_ENERGY_SNAP_RADIUS_S_label": "Energy snap radius (s)",
        "setting_ENERGY_SNAP_RADIUS_S_info": "Search radius around a pause-less word junction for the shared cut point: the cut is made at the quietest spot in the audio (never deeper than half a word into a neighbouring word). 0 = cut exactly at the middle of the junction.",
        "setting_BOUNDARY_EXTEND_MAX_S_label": "Max. cut shift to silence (s)",
        "setting_BOUNDARY_EXTEND_MAX_S_info": "If a cut at a pause or file edge still lies inside speech (whisperX timestamp too late/early), it is moved to the first quiet spot — at most this far. 0 = disabled.",
        "setting_COMMA_SPLIT_MIN_GAP_S_label": "Comma splits from pause (s)",
        "setting_COMMA_SPLIT_MIN_GAP_S_info": "A comma only splits clips if at least this pause follows (fast readers often do not pause at commas). Sentences that are too long are still split at a comma if needed. 0 = every comma splits (behaviour before 0.24.0).",
        "setting_JUNCTION_START_LEAD_S_label": "Cut lead at word junctions (s)",
        "setting_JUNCTION_START_LEAD_S_info": "whisperX often reports word starts too late at junctions without a pause. The shared cut point is therefore only searched up to this far BEFORE the reported start of the next word. Larger = earlier cut (less of the next word at the end of a clip, but a risk of clipping the end of the previous word).",
        "setting_PAUSE_MIN_S_label": "Minimum length of a real pause (s)",
        "setting_PAUSE_MIN_S_info": "From this length a quiet section in the audio (below speech level − 25 dB) counts as a real pause. Clip boundaries are placed there preferably, not at the (late) whisperX gaps. Short dips inside a word (stop consonants) stay below it.",
        "setting_START_EXTEND_MAX_S_label": "Max. pull-back of clip start (s)",
        "setting_START_EXTEND_MAX_S_info": "whisperX often reports sentence starts far too late. The clip start is pulled back to the end of the real pause before it — at most this far. If no real pause is found it stays unchanged. 0 = disabled.",
        "setting_BREATH_REDUCE_DB_label": "Attenuate breaths (dB)",
        "setting_BREATH_REDUCE_DB_info": "Breaths are detected with Respiro-en (sound characteristics, not loudness) and lowered by this many dB. Applies in Tab 2 and when cutting in Tab 3 (also on already processed files). Speech and timeline stay unchanged. 0 = off; typical 20 dB, please listen first.",
        "setting_BREATH_ROOMTONE_label": "Replace breaths with room tone (0/1)",
        "setting_BREATH_ROOMTONE_info": "1 = instead of attenuating, real room tone from the quietest breath-free pauses of the same recording is inserted (sounds more natural than empty pauses). Without usable room tone it attenuates. Needs BREATH_REDUCE_DB > 0.",
        "setting_BREATH_DETECT_THRESHOLD_label": "Breath detection threshold",
        "setting_BREATH_DETECT_THRESHOLD_info": "Respiro threshold. Lower = more sensitive (finds quiet breaths, more false hits), higher = stricter. 1.0 = breath detection off. Also active in segmentation: detected breaths never count as speech there.",
        "setting_BREATH_MIN_S_label": "Breath: minimum length (s)",
        "setting_BREATH_MIN_S_info": "Shorter breath hits are ignored.",
        "settings_group_speaker": "Speaker selection (Tab 2b)",
        "setting_SPEAKER_WINDOW_S_label": "Speaker: window length (s)",
        "setting_SPEAKER_WINDOW_S_info": "Length of the analysis windows. Shorter = finer at speaker changes but less reliable fingerprints.",
        "setting_SPEAKER_HOP_S_label": "Speaker: hop (s)",
        "setting_SPEAKER_HOP_S_info": "Spacing of the windows; sets the time accuracy of speaker changes (before snapping to the quietest spot).",
        "setting_SPEAKER_CLUSTER_DIST_label": "Grouping: distance",
        "setting_SPEAKER_CLUSTER_DIST_info": "Cosine distance above which two voices count as different. Smaller = more groups (too fine: tick several), larger = fewer (too coarse: two speakers in one group).",
        "setting_SPEAKER_TARGET_MIN_SIM_label": "Target voice: min similarity",
        "setting_SPEAKER_TARGET_MIN_SIM_info": "Similarity (cosine, 0-1) of a voice group to the remembered target voice above which it counts as the target; EVERYTHING else is removed. Higher = stricter (more material removed), lower = more generous (foreign voices might stay). The log shows the measured values per file (\"[speaker] AUTO ...\").",
        "setting_SPEAKER_WINDOW_MIN_SIM_label": "Target voice: min similarity per window",
        "setting_SPEAKER_WINDOW_MIN_SIM_info": "Second check inside the target group: sections (windows, smoothed over 5 windows) that resemble the target voice less than this value are removed additionally (catches foreign voices that slipped into the target group). 0 = off. Higher = stricter. The log shows the values of the target windows (5% value/median).",
        "setting_SPEAKER_AUTO_APPLY_label": "Apply target voice to all files automatically (1/0)",
        "setting_SPEAKER_AUTO_APPLY_info": "1 = files without a confirmed selection are cleaned automatically by the remembered target voice in Tab 3 and on export (all other voices removed). 0 = confirmed files only.",
        "setting_SPEAKER_WINDOW_SELF_label": "Window check against the file's own fingerprint (1/0)",
        "setting_SPEAKER_WINDOW_SELF_info": "1 = the window check compares with the fingerprint of the file's own selected target group (minutes of material) instead of the short reference clip. 0 = as up to 0.32.0 (reference clip).",
        "setting_CLIPCHECK_ENABLED_label": "Speaker check of clips (1 = on)",
        "setting_CLIPCHECK_ENABLED_info": "After Tab 3 and after the re-cut, short windows of every clip are compared with the target voice. Clips with a foreign voice (interjection, humming at the edge) get a 👤 in Tab 4 (A = start, E = end, M = middle, ! = whole clip). 0 = off.",
        "setting_CLIPCHECK_TRIM_label": "Cut foreign voice at the clip edge during re-cut (1 = yes)",
        "setting_CLIPCHECK_TRIM_info": "1 = “Auto-recut deficient clips” shortens flagged clips at the edge (only if at most the “max trim” is removed and enough remains) and adjusts the text. 0 = only flag.",
        "setting_CLIPCHECK_EMBED_label": "Clip check: use voice embedding (1 = yes)",
        "setting_CLIPCHECK_EMBED_info": "In addition to the pitch check, compare short windows with the target voice using the voice model. Inaccurate for short windows (many false alarms) — default 0.",
        "setting_CLIPPITCH_ENABLED_label": "Clip check: use pitch/level (1 = yes)",
        "setting_CLIPPITCH_ENABLED_info": "Detects foreign voices by a clearly different fundamental (e.g. male ~100 Hz in a female voice ~200 Hz), also for short, quiet interjections. Only helps when voices differ in pitch.",
        "setting_CLIPPITCH_SEMITONES_label": "Pitch check: distance in semitones",
        "setting_CLIPPITCH_SEMITONES_info": "From this many semitones away from the file's reference pitch, a voiced section counts as foreign (12 = one octave). Smaller = more sensitive, but more false alarms with lively intonation.",
        "setting_CLIPPITCH_UP_SEMITONES_label": "Pitch check: distance upwards (semitones)",
        "setting_CLIPPITCH_UP_SEMITONES_info": "Applies to target voices of 160 Hz and above: higher sections count as foreign only beyond this distance (the target voice itself often jumps up on exclamations). Low target voices use the normal distance.",
        "setting_CLIPPITCH_MIN_REL_DB_label": "Pitch check: min level relative to target voice (dB)",
        "setting_CLIPPITCH_MIN_REL_DB_info": "Deviating sections more than this many dB quieter than the target voice are ignored (practically inaudible, not transcribed by Whisper).",
        "setting_CLIPPITCH_MIN_S_label": "Pitch check: min length of section (s)",
        "setting_CLIPPITCH_MIN_S_info": "Shorter deviating sections are ignored (creaky voice, estimation errors).",
        "setting_CLIPPITCH_EDGE_S_label": "Pitch check: edge zone (s)",
        "setting_CLIPPITCH_EDGE_S_info": "If a foreign section lies within this time of the clip edge it counts as an edge interjection (can be cut out).",
        "setting_CLIPCHECK_WINDOW_S_label": "Clip check: window length (s)",
        "setting_CLIPCHECK_WINDOW_S_info": "Shorter = catches shorter interjections, but less reliable per window.",
        "setting_CLIPCHECK_HOP_S_label": "Clip check: step (s)",
        "setting_CLIPCHECK_HOP_S_info": "Smaller = more precise cut point, but more computing time.",
        "setting_CLIPCHECK_MIN_SIM_label": "Clip check: min similarity per window",
        "setting_CLIPCHECK_MIN_SIM_info": "Windows that resemble the target voice less than this value count as a foreign voice. Higher = stricter (more flags). The log shows the smallest value per flagged clip and the distribution over all clips — use it to tune the value.",
        "setting_CLIPCHECK_MIN_SPEECH_label": "Clip check: min speech fraction of a window",
        "setting_CLIPCHECK_MIN_SPEECH_info": "Windows that are mostly pause are not rated.",
        "setting_CLIPCHECK_MAX_TRIM_S_label": "Clip check: max trim (s)",
        "setting_CLIPCHECK_MAX_TRIM_S_info": "If more would be removed at the edge, the clip is only flagged (not shortened).",
        "setting_CLIPCHECK_MIN_KEEP_S_label": "Clip check: min length after trimming (s)",
        "setting_CLIPCHECK_MIN_KEEP_S_info": "If less would remain, the clip is only flagged.",
        "review_filter_foreign": "Only clips with a foreign voice (👤)",
        "clipcheck_btn": "👤 Check speakers of clips",
        "setting_SILENCE_TRIM_TOP_DB_label": "Edge trim threshold (dB)",
        "setting_SILENCE_TRIM_TOP_DB_info": "How much quieter than the loudest point in the clip counts as 'silence' and gets trimmed off the edges.",
        "setting_SILENCE_TRIM_MAX_S_label": "Max. edge trim (s)",
        "setting_SILENCE_TRIM_MAX_S_info": "Upper limit on how much the edge trim can cut per side (protects against swallowed words).",
        "setting_FADE_DURATION_S_label": "Fade-in/-out (s)",
        "setting_FADE_DURATION_S_info": "Short fade at each clip edge against click/breath residue.",
        "setting_WHISPERX_BATCH_SIZE_label": "whisperX batch size",
        "setting_WHISPERX_BATCH_SIZE_info": "How many audio chunks whisperX processes at once. Higher = faster, but needs more VRAM. Lower this on 'CUDA out of memory'.",
        "setting_RECLIP_MARGIN_S_label": "Auto-recut search window (s)",
        "setting_RECLIP_MARGIN_S_info": "How much extra context gets loaded left/right from the source file for the automatic re-cut (first attempt; each further attempt doubles/triples this value).",
        "setting_RECLIP_MAX_ATTEMPTS_label": "Auto-recut attempts",
        "setting_RECLIP_MAX_ATTEMPTS_info": "How many times to retry with a growing search window before giving up on the automatic re-cut.",
        "setting_PAUSEFILL_REL_DB_label": "Clean pauses: pause from (dB below speech)",
        "setting_PAUSEFILL_REL_DB_info": "Anything at least this many dB below the speech level counts as a pause (default 20).",
        "setting_PAUSEFILL_CLEAN_DB_label": "Clean pauses: already clean from (dB)",
        "setting_PAUSEFILL_CLEAN_DB_info": "Pauses at least this many dB below the speech level are clean and stay untouched. In between (default 20-30 dB) room tone is inserted.",
        "setting_PAUSEFILL_MIN_PAUSE_S_label": "Clean pauses: minimum length (s)",
        "setting_PAUSEFILL_MIN_PAUSE_S_info": "Shorter pauses are not touched.",
        "setting_PAUSEFILL_MARGIN_S_label": "Clean pauses: protective margin (s)",
        "setting_PAUSEFILL_MARGIN_S_info": "This much stays unchanged on both sides of a pause so word endings are never clipped.",
        "setting_SILENCE_SKIP_WINDOW_S_label": "Silence analysis window (s)",
        "setting_SILENCE_SKIP_WINDOW_S_info": "Window size for the silence pre-check before separation (Tab 2).",
        "setting_SILENCE_SKIP_MIN_DURATION_S_label": "Minimum silence to skip (s)",
        "setting_SILENCE_SKIP_MIN_DURATION_S_info": "A silent passage at least this long is no longer sent through separation, but kept as-is.",
        "setting_SILENCE_SKIP_RMS_THRESHOLD_label": "Silence level threshold",
        "setting_SILENCE_SKIP_RMS_THRESHOLD_info": "Loudness threshold (RMS) below which a time window counts as silence.",
        "setting_SILENCE_SKIP_CROSSFADE_S_label": "Crossfade at silence seams (s)",
        "setting_SILENCE_SKIP_CROSSFADE_S_info": "Blend between skipped silence and separation result, against audible clicks.",
        "setting_NISQA_MOS_RED_THRESHOLD_label": "NISQA warning threshold",
        "setting_NISQA_MOS_RED_THRESHOLD_info": "NISQA score (1-5) below which a clip is flagged red in the Review tab.",
        "setting_CTC_CHECK_ENABLED_label": 'Edge check on (1/0)',
        "setting_CTC_CHECK_ENABLED_info": 'Runs with the round-trip button: finds extra audio at the start/end of a clip that is not in the transcript (e.g. a loud "ARD", long pause, then the sentence) - via level contour and CTC decoding. Finding = round-trip score halved (red); "Re-cut bad clips automatically" trims it.',
        "setting_CTC_EXTRA_SPEECH_REL_DB_label": 'Edge check: silence threshold (dB below level)',
        "setting_CTC_EXTRA_SPEECH_REL_DB_info": 'Level below (90th percentile of the clip minus this value) counts as silence. Larger = only very quiet spots count as pause. Initial value, not calibrated.',
        "setting_CTC_ISLAND_PAUSE_MIN_S_label": 'Edge check: min pause after edge piece (s)',
        "setting_CTC_ISLAND_PAUSE_MIN_S_info": 'Minimum length of the pause after a short edge piece for it to count as extra audio (e.g. "ARD" + 0.9 s silence). Smaller = more sensitive.',
        "setting_CTC_ISLAND_MAX_S_label": 'Edge check: longest edge piece (s)',
        "setting_CTC_ISLAND_MAX_S_info": 'A speech piece at the edge shorter than this and followed by a long pause is suspicious (the actual sentence must be at least twice as long).',
        "setting_CTC_EXTRA_CHARS_MIN_label": 'Edge check: min extra letters',
        "setting_CTC_EXTRA_CHARS_MIN_info": 'This many letters that CTC decoding hears before the first / after the last transcript text count as a finding. Smaller = stricter.',
        "setting_ASR_CONFIDENCE_RED_THRESHOLD_label": "Round-trip warning threshold",
        "setting_ASR_CONFIDENCE_RED_THRESHOLD_info": "Round-trip score (0-1, 1=perfect match with an independent re-transcription) below which a clip is flagged red in the Review tab.",
        "setting_TARGET_LUFS_label": "Target loudness (LUFS)",
        "setting_TARGET_LUFS_info": "Uniform loudness normalization on export (XTTS + RVC).",
    },
}


def t(lang: str, key: str, **kwargs) -> str:
    template = STRINGS.get(lang, STRINGS["de"]).get(key, key)
    return template.format(**kwargs) if kwargs else template
