"""
Round-Trip-Check für Tab 4 (Review): transkribiert jeden fertigen Clip noch
einmal, komplett unabhängig von der ursprünglichen Segmentierung (kein
gemeinsamer Kontext, keine Wort-Alignment-Daten), und vergleicht das Ergebnis
per Wort-Fehlerrate (WER) mit dem zugewiesenen Text.

Deckt genau die Fehlerklasse auf, die ein reiner Alignment-Konfidenzwert
verschluckt: ein Clip, dem ein Nachbarwort/eine Pause mit ins Audio gerutscht
ist, hat einen korrekt erkannten Text für die eigentlichen Wörter (hohe
Alignment-Konfidenz möglich) — aber die isolierte Neu-Transkription des
tatsächlichen Audios enthält dann ein Wort zu viel/zu wenig, was die WER
deutlich sichtbar macht.

Läuft als EIGENSTÄNDIGER Subprozess (siehe CLI-Einstiegspunkt unten, analog
zu segment_and_transcribe.py seit 0.20.7) — GPU-Speicher wird beim Beenden
garantiert freigegeben, unabhängig davon was faster-whisper/CTranslate2
intern an Speicher gecacht halten.
"""
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import SEGMENTS_DIR, ROUNDTRIP_MODEL, ROUNDTRIP_COMPUTE_TYPE, WHISPERX_LANGUAGE
from modules.segment_and_transcribe import load_manifest, save_manifest
from modules.torchaudio_compat import ensure_patched as ensure_torchaudio_compat
from modules.text_compare import normalize_word, word_error_rate
from modules import ctc_check

_model = None


def _load_model():
    global _model
    if _model is None:
        ensure_torchaudio_compat()
        from faster_whisper import WhisperModel
        _model = WhisperModel(ROUNDTRIP_MODEL, device="cuda", compute_type=ROUNDTRIP_COMPUTE_TYPE)
    return _model


def score_clip(clip_path: Path, expected_text: str, language: str = WHISPERX_LANGUAGE) -> float:
    """Nur der Score von transcribe_and_score() (Kompatibilität)."""
    return transcribe_and_score(clip_path, expected_text, language)[0]


def transcribe_and_score(clip_path: Path, expected_text: str, language: str = WHISPERX_LANGUAGE) -> tuple:
    """Gibt (score, asr_text) zurück. score: 0-1 (1 = perfekte Übereinstimmung) (1 = perfekte Übereinstimmung), oder None
    bei Fehler (Datei fehlt, Transkription schlägt fehl).

    Zusätzlich zum WER-basierten Gesamtscore ein härterer, gezielter Check
    für das ERSTE und LETZTE Wort: ein einzelnes fehlendes/zusätzliches Wort
    am Rand senkt den reinen WER-Durchschnitt bei einem langen Satz kaum
    merklich ab (1 von 15 Wörtern -> nur -0.07) — genau das ist aber die
    Fehlerklasse, die die Clip-Grenzen betrifft (siehe Praxisbeispiel:
    fehlendes "Die" am Anfang, WER-Score allein 0.93, deutlich zu hoch). Bei
    einem Rand-Wort-Mismatch wird der Score deshalb zusätzlich gedeckelt."""
    if not clip_path.exists():
        return None, None
    try:
        model = _load_model()
        # beam_size=1 wäre reine Greedy-Dekodierung — bekannt dafür, bei
        # kurzen, kontextlosen Audioschnipseln eher ein Rand-Wort zu
        # verschlucken oder zu halluzinieren, auch wenn das Audio selbst in
        # Ordnung ist. beam_size=5 (Whisper-üblicher Standard) ist deutlich
        # robuster, kostet dafür etwas mehr Zeit pro Clip.
        segments, _info = model.transcribe(str(clip_path), language=language, beam_size=5)
        roundtrip_text = " ".join(seg.text.strip() for seg in segments).strip()

        wer = word_error_rate(expected_text, roundtrip_text)
        score = max(0.0, 1.0 - wer)

        ref_words = [w for w in (normalize_word(w) for w in expected_text.split()) if w]
        hyp_words = [w for w in (normalize_word(w) for w in roundtrip_text.split()) if w]
        if ref_words and not hyp_words:
            score = 0.0
        elif ref_words and hyp_words:
            # Proportional abwerten statt hart auf einen festen Wert zu
            # deckeln (vorher: min(score, 0.5) — das setzte JEDEN
            # Rand-Mismatch auf exakt denselben Wert 0.5, unabhängig davon,
            # wie gut der Rest war. Dadurch sahen ein knapp daneben
            # liegender und ein stark abweichender Clip im Score identisch
            # aus, UND es erzeugte eine auffällige Häufung exakt gleicher
            # Werte. Multiplikation erhält die Rangfolge zwischen Clips,
            # straft Rand-Fehler aber weiterhin klar genug ab, um unter
            # der Standard-Warnschwelle zu landen.
            # (0.26.2 milderte den Abzug bei ähnlich geschriebenen Rand-Wörtern ab —
            # in 0.26.3 zurückgenommen: dadurch wurde ein tatsächlich abgeschnittenes
            # Ende grün. Qualität vor Menge: lieber ein paar Fehlalarme prüfen.)
            boundary_mismatch = ref_words[0] != hyp_words[0] or ref_words[-1] != hyp_words[-1]
            if boundary_mismatch:
                score = score * 0.5

        # CTC-Check (0.28.0): Extra-Sprache am Rand / abgeschnittenes Randwort,
        # was die reine Neu-Transkription nicht sieht. Befund -> Score halbiert.
        if ctc_check.check_enabled():
            ctc = ctc_check.analyze_clip(clip_path, expected_text, language)
            if ctc:
                print(f"[ctc] {clip_path.stem}: Messwerte: {ctc['diag']}", flush=True)
            if ctc and ctc["problems"]:
                score = score * 0.5
                print(f"[ctc] {clip_path.stem}: " + "; ".join(ctc["problems"]), flush=True)

        score = round(score, 3)
        if score < 0.95:
            # Diagnose (0.24.2): Referenztext und was die unabhängige
            # Neu-Transkription tatsächlich gehört hat — daran sieht man, ob
            # ein Rand-Wort fehlt/zusätzlich da ist oder die Erkennung selbst
            # danebenliegt (Eigennamen, Zahlen).
            print(f"[roundtrip] {clip_path.stem}: Score {score:.2f} | Text: {expected_text!r} | "
                  f"ASR: {roundtrip_text!r}", flush=True)
        return score, roundtrip_text
    except Exception as e:
        print(f"[roundtrip] Fehler bei {clip_path.name}: {e}")
        return None, None


def clip_signature(entry) -> str:
    """Fingerabdruck dessen, was bewertet wurde: Text + Clip-Datei (Größe, Änderungszeit).
    Ändert sich Text, Zuschnitt oder Trim in Tab 4, ändert sich die Signatur (0.31.3)."""
    import hashlib
    p = SEGMENTS_DIR / entry.clip_filename
    try:
        st = p.stat()
        fs = f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        fs = "none"
    return hashlib.sha1(f"{entry.text}|{fs}".encode("utf-8")).hexdigest()[:16]


def needs_scoring(entry, red_threshold: float) -> bool:
    """Neu bewerten, wenn noch nie bewertet, rot, oder seit der Bewertung geändert."""
    if entry.asr_confidence is None:
        return True
    if entry.asr_confidence < red_threshold:
        return True
    return getattr(entry, "rt_sig", None) != clip_signature(entry)


def score_all(progress_cb=None, only_pending: bool = False) -> tuple[int, int]:
    """Prüft Clips im Manifest. Gibt (geprüft, fehlgeschlagen) zurück.
    only_pending=True (seit 0.31.3): nur rote, noch nicht bewertete und seit der letzten
    Bewertung geänderte Clips (Text, Zuschnitt, Trim). Spart bei langen Listen viel Zeit.
    Speichert nach JEDEM Clip (gleiches Prinzip wie Tab 3 seit 0.17.1) —
    ein Abbruch mittendrin verliert nicht die bereits geprüften Clips."""
    from modules import settings as _settings
    entries = load_manifest()
    thr = _settings.get("ASR_CONFIDENCE_RED_THRESHOLD")
    todo = [e for e in entries if (not only_pending) or needs_scoring(e, thr)]
    if only_pending:
        print(f"[roundtrip] {len(todo)} von {len(entries)} Clip(s) werden neu bewertet (rot, ungeprüft oder geändert)", flush=True)
    scored, failed = 0, 0
    total = len(todo)
    for i, e in enumerate(todo, start=1):
        score, asr_text = transcribe_and_score(SEGMENTS_DIR / e.clip_filename, e.text)
        if score is not None:
            e.asr_confidence = score
            e.asr_text = asr_text
            e.rt_sig = clip_signature(e)
            scored += 1
        else:
            failed += 1
        save_manifest(entries)
        if progress_cb:
            progress_cb(i, total, e.id)
    return scored, failed


if __name__ == "__main__":
    # Eigenständiger Subprozess-Einstiegspunkt (siehe app.py,
    # handle_roundtrip_check) — gleiches Prinzip wie
    # modules/segment_and_transcribe.py seit 0.20.7: garantiert vollständige
    # GPU-Speicherfreigabe beim Beenden, unabhängig davon was
    # faster-whisper/CTranslate2 intern gecacht halten.
    def _cli_progress_cb(i, total, clip_id):
        print(f"PDG_PROGRESS {i} {total} {clip_id}", flush=True)

    import sys as _sys
    _scored, _failed = score_all(progress_cb=_cli_progress_cb, only_pending="--pending" in _sys.argv)
    print(f"PDG_DONE {_scored} {_failed}", flush=True)
