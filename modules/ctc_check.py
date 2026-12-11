"""
CTC-Check (seit 0.28.0): prüft jeden fertigen Clip per erzwungener Ausrichtung
(Forced Alignment) des erwarteten Transkripts auf das Audio — mit dem
wav2vec2-CTC-Alignment-Modell, das whisperX ohnehin für die Wortzeiten nutzt
(kein zusätzlicher Download).

Was der Round-Trip-Check (unabhängige Neu-Transkription) nicht sieht:
 - EXTRA-SPRACHE am Rand, die nicht im Transkript steht (z.B. ein "...ARD..."
   vor dem ersten Wort): zwischen Clipanfang und erstem ausgerichteten Wort
   liegt hörbare Energie.
 - ein am Rand ABGESCHNITTENES Wort: das erste/letzte Wort wird schlecht
   ausgerichtet (niedriger Score) bzw. reicht bis an den Clip-Rand.

Der Check ändert NICHTS am Audio. Er wird in roundtrip_check.transcribe_and_score
eingebunden: bei einem Befund wird der Round-Trip-Score halbiert (wie bei einem
Rand-Wort-Mismatch) -> der Clip wird rot markiert und von "Mangelhafte Clips
automatisch neu schneiden" aufgegriffen. modules/reclip.py nutzt zusätzlich die
Wortzeiten (Extra-Sprache am Rand wird abgetrimmt).

Schwellen (CTC_EXTRA_SPEECH_REL_DB, CTC_EXTRA_SPEECH_MIN_S, CTC_EDGE_SCORE_MIN)
sind Erstwerte, NICHT an echten Daten kalibriert -> im Einstellungen-Tab
anpassbar; pro Clip steht eine Messzeile im Log (`[ctc] ... Messwerte`).
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import WHISPERX_LANGUAGE
from modules import settings, pause_detect
from modules.torchaudio_compat import ensure_patched as ensure_torchaudio_compat

SR = 16000
_align = None  # (model, metadata, language, device)


def _load_align(language: str, device: str):
    global _align
    if _align is not None and _align[2] == language and _align[3] == device:
        return _align[0], _align[1]
    ensure_torchaudio_compat()
    import whisperx
    model, meta = whisperx.load_align_model(language_code=language, device=device)
    _align = (model, meta, language, device)
    return model, meta


def _load_audio_16k(path: Path) -> np.ndarray:
    import librosa
    audio, sr = sf.read(str(path), always_2d=True)
    audio = audio.mean(axis=1).astype(np.float32)
    if sr != SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    return np.ascontiguousarray(audio)


def align_words(audio16: np.ndarray, text: str, language: str = WHISPERX_LANGUAGE, device: str = "cuda"):
    """Erzwungene Ausrichtung. Gibt Wörter [{text,start,end,score}] zurück
    (nur ausrichtbare; Zahlen/Sonderzeichen ohne Zeiten entfallen)."""
    import whisperx
    model, meta = _load_align(language, device)
    dur = len(audio16) / SR
    seg = [{"text": text, "start": 0.0, "end": dur}]
    res = whisperx.align(seg, model, meta, audio16, device=device)
    words = []
    for s in res.get("segments", []):
        for w in s.get("words", []):
            if "start" in w and "end" in w:
                words.append({"text": w["word"], "start": float(w["start"]), "end": float(w["end"]),
                              "score": float(w.get("score", 0.0) or 0.0)})
    return words


def evaluate(words, dur: float, env_db: np.ndarray, hop_t: float, rel_db: float,
             edge_score_min: float, extra_speech_min_s: float) -> dict:
    """Reine Auswertung (ohne Modell, testbar). `rel_db`: Energie über
    (90.-Perzentil des Clips - rel_db) gilt als Sprache/Geräusch. Gibt ein Dict
    mit Messwerten, `diag` (Kurzzeile fürs Log) und `problems` (Liste kurzer
    Texte) zurück; leere Liste = unauffällig.

    0.28.1: Die Score-Regeln für Randwörter sind standardmäßig AUS
    (edge_score_min = 0): im Praxistest 0.28.0 waren die Scores des ersten/
    letzten Worts bei einwandfreien Clips niedrig (0.14-0.57) -> Fehlalarme.
    Die "Wort berührt den Rand"-Regel entfiel. Die Messwerte stehen weiter im
    Log (`diag`) zur Kalibrierung."""
    out = {"n_words": len(words), "problems": [], "lead_speech_s": 0.0, "tail_speech_s": 0.0,
           "first_start": None, "last_end": None, "first_score": None, "last_score": None,
           "lead_max_rel_db": None, "tail_max_rel_db": None, "diag": "keine Wörter ausrichtbar"}
    if not words:
        return out  # nichts ausrichtbar (z.B. nur Zahlen) -> kein Urteil
    first, last = words[0], words[-1]
    out.update(first_start=first["start"], last_end=last["end"],
               first_score=first["score"], last_score=last["score"])
    p90 = float(np.percentile(env_db, 90))
    thr_db = p90 - rel_db
    speech = env_db >= thr_db

    def region(t0, t1):
        i0, i1 = max(0, int(t0 / hop_t)), min(len(speech), int(t1 / hop_t))
        if i1 <= i0:
            return 0.0, None
        return float(speech[i0:i1].sum()) * hop_t, float(env_db[i0:i1].max() - p90)

    # Energie VOR dem ersten / NACH dem letzten ausgerichteten Wort (mit 40 ms Toleranz)
    out["lead_speech_s"], out["lead_max_rel_db"] = region(0.0, first["start"] - 0.04)
    out["tail_speech_s"], out["tail_max_rel_db"] = region(last["end"] + 0.04, dur)
    fmt = lambda v: "-" if v is None else f"{v:.0f}"
    out["diag"] = (f"Wörter {first['start']:.2f}-{last['end']:.2f} s von {dur:.2f} s, Score erstes/letztes "
                   f"{first['score']:.2f}/{last['score']:.2f}, vor 1. Wort {out['lead_speech_s']:.2f} s über Schwelle "
                   f"(max {fmt(out['lead_max_rel_db'])} dB rel.), nach letztem {out['tail_speech_s']:.2f} s "
                   f"(max {fmt(out['tail_max_rel_db'])} dB rel.)")
    if out["lead_speech_s"] >= extra_speech_min_s:
        out["problems"].append(
            f"{out['lead_speech_s']:.2f} s Sprache/Geräusch VOR dem ersten Wort „{first['text']}“ (Wortbeginn {first['start']:.2f} s)")
    if out["tail_speech_s"] >= extra_speech_min_s:
        out["problems"].append(
            f"{out['tail_speech_s']:.2f} s Sprache/Geräusch NACH dem letzten Wort „{last['text']}“ (Wortende {last['end']:.2f} s)")
    if edge_score_min > 0:
        if first["score"] < edge_score_min:
            out["problems"].append(f"erstes Wort „{first['text']}“ schlecht ausgerichtet (Score {first['score']:.2f})")
        if last["score"] < edge_score_min:
            out["problems"].append(f"letztes Wort „{last['text']}“ schlecht ausgerichtet (Score {last['score']:.2f})")
    return out


def analyze_clip(clip_path: Path, text: str, language: str = WHISPERX_LANGUAGE, device: str = "cuda"):
    """Voller Check eines Clips. Gibt das evaluate()-Dict zurück (mit zusätzlich
    `dur` und `words`) oder None, wenn nicht möglich (Datei fehlt, Modell lädt
    nicht, Text leer)."""
    if not clip_path.exists() or not (text or "").strip():
        return None
    try:
        audio = _load_audio_16k(clip_path)
        dur = len(audio) / SR
        words = align_words(audio, text, language, device)
        env_db, hop_t = pause_detect.envelope_db(audio, SR)
        res = evaluate(words, dur, env_db, hop_t, float(settings.get("CTC_EXTRA_SPEECH_REL_DB")),
                       float(settings.get("CTC_EDGE_SCORE_MIN")), float(settings.get("CTC_EXTRA_SPEECH_MIN_S")))
        res["dur"] = dur
        res["words"] = words
        return res
    except Exception as e:
        global _warned
        if not _warned:
            print(f"[ctc] CTC-Check nicht möglich ({type(e).__name__}: {e}) -> übersprungen", flush=True)
            _warned = True
        return None


_warned = False


def check_enabled() -> bool:
    return int(settings.get("CTC_CHECK_ENABLED")) == 1
