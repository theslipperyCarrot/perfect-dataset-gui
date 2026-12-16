"""
Automatisches Nachschneiden von Clips mit schlechtem Round-Trip-Score
("Kontrollschleife", Idee von Pete): für jeden Clip unterhalb der Round-
Trip-Warnschwelle wird versucht, ihn anhand eines erweiterten Zeitfensters
aus der Quelldatei neu zu schneiden (siehe
modules/segment_and_transcribe.reclip_entry), danach erneut per Round-Trip
verifiziert.

Sicherheitsnetz: Bringt der Neu-Zuschnitt keine Verbesserung (oder schlägt
fehl), wird auf den ORIGINAL-Clip zurückgefallen — kein Risiko, einen
ohnehin schon mangelhaften Clip noch schlechter zu machen. Der Clip bleibt
dann für die manuelle Kontrolle (Trimm-Tool in Tab 4) markiert.

Läuft als eigenständiger Subprozess (gleiches Prinzip wie
segment_and_transcribe.py/roundtrip_check.py) — GPU-Speicher wird beim
Beenden garantiert freigegeben.
"""
import shutil
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import SEGMENTS_DIR, PROCESSED_DIR, WHISPERX_LANGUAGE
from modules import settings
from modules.segment_and_transcribe import load_manifest, save_manifest, reclip_entry, extract_clip_audio
from modules.roundtrip_check import transcribe_and_score, clip_signature
from modules import ctc_check
from modules import clip_speaker
from modules.text_compare import word_error_rate

import soundfile as sf


def _foreign_trim(entry, rec, clip_path, source_path, language, threshold):
    """Schneidet eine am Rand erkannte Fremdstimme (clip_speaker, seit 0.33.0) aus dem Clip.
    Der Text wird um die am Rand wegfallenden Wörter gekürzt: die Neu-Transkription des gekürzten Audios
    entscheidet, wie viele Randwörter (0–4) wegfallen. Gibt (score, audio, sr, ns, ne, text, asr_text) zurück
    oder None (nichts zu tun / nicht sicher genug)."""
    ts, te = rec.get("trim_start"), rec.get("trim_end")
    if ts is None and te is None:
        return None
    ns = entry.start_s + (ts if ts is not None else 0.0)
    ne = (entry.start_s + te) if te is not None else entry.end_s
    if ne - ns < 0.5:
        return None
    cand_audio, sr = extract_clip_audio(source_path, ns, ne)
    tmp_path = SEGMENTS_DIR / f"_reclip_candidate_{entry.id}.wav"
    try:
        sf.write(str(tmp_path), cand_audio, sr, subtype="PCM_16")
        _s0, asr_text = transcribe_and_score(tmp_path, entry.text, language=language)
        if asr_text is None:
            return None
        words = entry.text.split()
        best = None   # (wer, n_start, n_end, text)
        for a in range(0, 13 if ts is not None else 1):
            for b in range(0, 13 if te is not None else 1):
                if a + b >= len(words):
                    continue
                cand = " ".join(words[a:len(words) - b])
                wer = word_error_rate(cand, asr_text)
                # bei gleichem Fehler lieber weniger Wörter streichen
                key = (round(wer, 3), a + b)
                if best is None or key < best[0]:
                    best = (key, a, b, cand)
        if best is None or best[0][0] > 0.35:
            print(f"[reclip] {entry.id}: Fremdstimme am Rand, aber Text passt nach dem Kürzen nicht "
                  f"(Rest-WER {best[0][0] if best else '-'}) — Clip bleibt markiert", flush=True)
            return None
        _k, a, b, new_text = best
        score, asr2 = transcribe_and_score(tmp_path, new_text, language=language)
    finally:
        tmp_path.unlink(missing_ok=True)
    if score is None:
        return None
    print(f"[reclip] {entry.id}: Fremdstimme-Kürzung berechnet ({rec.get('status')}): {entry.start_s:.2f}-{entry.end_s:.2f} -> "
          f"{ns:.2f}-{ne:.2f}, Wörter weg: Anfang {a}, Ende {b}; Score {entry.asr_confidence if entry.asr_confidence is None else round(entry.asr_confidence, 2)} -> {score:.2f}", flush=True)
    return score, cand_audio, sr, ns, ne, new_text, asr2


def reclip_all(device: str = "cuda", language: str = WHISPERX_LANGUAGE, progress_cb=None) -> tuple[int, int, int]:
    """Geht alle Clips unterhalb der Round-Trip-Warnschwelle durch und
    versucht, sie neu zu schneiden. Speichert nach JEDEM Clip (gleiches
    Prinzip wie Tab 3 seit 0.17.1).

    Gibt (verbessert, weiterhin_mangelhaft, uebersprungen) zurück."""
    from modules import pdg_log
    print(pdg_log.settings_line("segmentation"), flush=True)
    entries = load_manifest()
    threshold = settings.get("ASR_CONFIDENCE_RED_THRESHOLD")
    margin = settings.get("RECLIP_MARGIN_S")
    max_attempts = int(settings.get("RECLIP_MAX_ATTEMPTS"))

    flags = clip_speaker.load_flags() if (int(settings.get("CLIPCHECK_ENABLED")) == 1 and int(settings.get("CLIPCHECK_TRIM")) == 1) else {}

    def _trim_rec(e):
        rec = clip_speaker.flag_for(e, flags) if flags else None
        if rec and (rec.get("trim_start") is not None or rec.get("trim_end") is not None):
            return rec
        return None

    candidates = [e for e in entries
                  if (e.asr_confidence is not None and e.asr_confidence < threshold) or _trim_rec(e)]
    total = len(candidates)
    improved, still_bad, skipped = 0, 0, 0
    foreign_cut = 0

    for idx, entry in enumerate(candidates, start=1):
        clip_path = SEGMENTS_DIR / entry.clip_filename
        source_path = PROCESSED_DIR / entry.source_file
        original_score = entry.asr_confidence

        if not clip_path.exists() or not source_path.exists():
            skipped += 1
            if progress_cb:
                progress_cb(idx, total, entry.id)
            continue

        # Fremdstimme am Rand (seit 0.33.0): zuerst herausschneiden; danach läuft bei Bedarf der
        # normale Ablauf mit dem gekürzten Clip weiter.
        trec = _trim_rec(entry)
        if trec is not None:
            res = _foreign_trim(entry, trec, clip_path, source_path, language, threshold)
            floor = min(original_score if original_score is not None else 0.0, threshold) - 0.05
            if res is not None and res[0] >= floor and (res[4] - res[3]) >= float(settings.get("CLIPCHECK_MIN_KEEP_S")) - 0.05:
                score, audio, sr, new_start, new_end, new_text, new_asr = res
                sf.write(str(clip_path), audio, sr, subtype="PCM_16")
                entry.start_s = round(new_start, 3)
                entry.end_s = round(new_end, 3)
                entry.duration_s = round(len(audio) / sr, 3)
                entry.text = new_text
                entry.asr_confidence = score
                entry.asr_text = new_asr
                entry.rt_sig = clip_signature(entry)
                flags.pop(entry.clip_filename, None)
                cur = clip_speaker.load_flags()
                cur.pop(entry.clip_filename, None)
                clip_speaker.save_flags(cur)
                foreign_cut += 1
                original_score = score
                save_manifest(entries)
                if score >= threshold:
                    if progress_cb:
                        progress_cb(idx, total, entry.id)
                    continue
            elif res is not None:
                print(f"[reclip] {entry.id}: Kürzen wegen Fremdstimme verworfen (Score {res[0]:.2f} zu niedrig)", flush=True)
        if original_score is None or original_score >= threshold:
            if progress_cb:
                progress_cb(idx, total, entry.id)
            continue

        # Original sichern (im Speicher) -> garantierter Rückfall, falls
        # kein Versuch eine Verbesserung bringt.
        original_bytes = clip_path.read_bytes()
        original_start, original_end, original_duration = entry.start_s, entry.end_s, entry.duration_s

        best_result = None  # (score, audio, sr, new_start, new_end, asr_text)

        # Versuch 0 (seit 0.28.0, neu in 0.28.2): Extra-Audio am Rand (Insel vor/nach
        # langer Pause bzw. CTC-Dekodierung) abtrimmen (z.B. "...ARD..." vor dem ersten Wort). Das kann der
        # Fenster-Neuzuschnitt unten nicht, weil dort nur Wörter des Transkripts
        # gesucht werden.
        if ctc_check.check_enabled():
            ctc = ctc_check.analyze_clip(clip_path, entry.text, language=language, device=device)
            if ctc and (ctc.get("trim_start_s") is not None or ctc.get("trim_end_s") is not None):
                trim_s = ctc.get("trim_start_s") is not None
                trim_e = ctc.get("trim_end_s") is not None
                if trim_s or trim_e:
                    ns = entry.start_s + (ctc["trim_start_s"] if trim_s else 0.0)
                    ne = entry.start_s + ctc["trim_end_s"] if trim_e else entry.end_s
                    if ne - ns >= 0.5:
                        cand_audio, sr = extract_clip_audio(source_path, ns, ne)
                        tmp_path = SEGMENTS_DIR / f"_reclip_candidate_{entry.id}.wav"
                        try:
                            sf.write(str(tmp_path), cand_audio, sr, subtype="PCM_16")
                            cand_score, cand_text = transcribe_and_score(tmp_path, entry.text, language=language)
                        finally:
                            tmp_path.unlink(missing_ok=True)
                        print(f"[reclip] {entry.id}: CTC-Trimm (Anfang {'ja' if trim_s else 'nein'}, "
                              f"Ende {'ja' if trim_e else 'nein'}): {entry.start_s:.2f}-{entry.end_s:.2f} -> "
                              f"{ns:.2f}-{ne:.2f}, Score vorher {original_score:.2f} -> "
                              f"{'n/a' if cand_score is None else f'{cand_score:.2f}'}", flush=True)
                        if cand_score is not None:
                            best_result = (cand_score, cand_audio, sr, ns, ne, cand_text)

        for attempt in range(1, max_attempts + 1):
            if best_result is not None and best_result[0] >= threshold:
                break
            window_margin = margin * attempt
            ok, new_start, new_end, _wer = reclip_entry(
                entry, entry.start_s - window_margin, entry.end_s + window_margin,
                device=device, language=language,
            )
            if not ok:
                print(f"[reclip] {entry.id}: Versuch {attempt}/{max_attempts}: kein Neu-Zuschnitt möglich "
                      f"(keine Wörter im Fenster oder Quelldatei fehlt)", flush=True)
                continue

            candidate_audio, sr = extract_clip_audio(source_path, new_start, new_end)
            tmp_path = SEGMENTS_DIR / f"_reclip_candidate_{entry.id}.wav"
            try:
                sf.write(str(tmp_path), candidate_audio, sr, subtype="PCM_16")
                candidate_score, candidate_text = transcribe_and_score(tmp_path, entry.text, language=language)
            finally:
                tmp_path.unlink(missing_ok=True)

            print(f"[reclip] {entry.id}: Versuch {attempt}/{max_attempts} (Fenster ±{window_margin:.1f}s): "
                  f"Score vorher {original_score:.2f} -> Kandidat "
                  f"{'n/a' if candidate_score is None else f'{candidate_score:.2f}'}", flush=True)
            if candidate_score is not None and (best_result is None or candidate_score > best_result[0]):
                best_result = (candidate_score, candidate_audio, sr, new_start, new_end, candidate_text)
            if best_result is not None and best_result[0] >= threshold:
                break  # gut genug -> weitere (teurere) Versuche mit größerem Fenster sparen

        if best_result is not None and best_result[0] > original_score:
            score, audio, sr, new_start, new_end, new_text = best_result
            sf.write(str(clip_path), audio, sr, subtype="PCM_16")
            entry.start_s = round(new_start, 3)
            entry.end_s = round(new_end, 3)
            entry.duration_s = round(len(audio) / sr, 3)
            entry.asr_confidence = score
            entry.asr_text = new_text
            entry.rt_sig = clip_signature(entry)
            if score >= threshold:
                improved += 1
            else:
                still_bad += 1  # besser, aber noch nicht über der Schwelle
        else:
            # Keine Verbesserung -> Original unangetastet lassen (Datei war
            # ohnehin nicht verändert, nur zur Klarheit hier explizit)
            clip_path.write_bytes(original_bytes)
            entry.start_s, entry.end_s, entry.duration_s = original_start, original_end, original_duration
            entry.asr_confidence = original_score
            entry.rt_sig = clip_signature(entry)
            still_bad += 1

        save_manifest(entries)
        if progress_cb:
            progress_cb(idx, total, entry.id)

    reclip_tmp_dir = PROCESSED_DIR / "_reclip_tmp"
    if reclip_tmp_dir.exists():
        shutil.rmtree(reclip_tmp_dir, ignore_errors=True)

    print(f"PDG_FOREIGN {foreign_cut}", flush=True)
    return improved, still_bad, skipped


if __name__ == "__main__":
    # Eigenständiger Subprozess-Einstiegspunkt (siehe app.py,
    # handle_reclip) — gleiches Prinzip wie segment_and_transcribe.py seit
    # 0.20.7 / roundtrip_check.py seit 0.22.0: garantiert vollständige
    # GPU-Speicherfreigabe beim Beenden.
    def _cli_progress_cb(i, total, clip_id):
        print(f"PDG_PROGRESS {i} {total} {clip_id}", flush=True)

    _improved, _still_bad, _skipped = reclip_all(progress_cb=_cli_progress_cb)
    print(f"PDG_DONE {_improved} {_still_bad} {_skipped}", flush=True)
