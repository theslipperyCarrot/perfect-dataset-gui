"""
Rand-Check (seit 0.28.0, neu gebaut in 0.28.2): findet Extra-Audio am Clip-
Anfang oder -Ende, das NICHT im Transkript steht — z.B. ein lautes "...ARD..."
mit langer Pause davor/dahinter. Round-Trip (Whisper) und NISQA sehen das nicht:
Whisper lässt kurze Einwürfe am Rand wegen seines Sprachmodells oft einfach
aus, NISQA bewertet nur die Klangqualität.

Erkennung (zwei unabhängige Signale, Befund = eines davon):

 1. INSEL-CHECK (rein aus dem Pegelverlauf, braucht kein Modell): Am Clip-Rand
    steht ein kurzes Sprachstück (<= CTC_ISLAND_MAX_S), danach eine lange Pause
    (>= CTC_ISLAND_PAUSE_MIN_S), danach der eigentliche Satz (mindestens doppelt
    so lang). Das ist die typische Form von "ARD, Pause, Satz". Kurze erste
    Sätze ("Hallo.", Pause, langer Satz) sehen genauso aus; deshalb gilt der
    Befund NICHT, wenn die CTC-Dekodierung (Signal 2) zeigt, dass das
    Randstück dem Anfang/Ende des Transkripts entspricht.
 2. CTC-DEKODIERUNG: wav2vec2 (das whisperX-Alignment-Modell, kein Download)
    liefert greedy Buchstaben mit Zeiten. Stehen vor/hinter dem verankerten
    Transkript mindestens CTC_EXTRA_CHARS_MIN zusätzliche Buchstaben, ist da
    Text, der nicht im Transkript steht. (Anders als Whisper hat das Modell
    keine Sprachmodell-Tendenz, Einwürfe wegzulassen.)

Warum KEINE erzwungene Ausrichtung (0.28.0/0.28.1): sie dehnt das erste Wort
bis an den Clipanfang und das letzte bis ans Ende (Messwerte im Log: alle Clips
"Wörter 0.00-<Clipende>"), Extra-Audio am Rand bleibt dadurch unsichtbar. Die
Wort-Scores waren bei guten Clips niedrig (Fehlalarme) und sind entfallen.

Der Check ändert NICHTS am Audio. Er wird in roundtrip_check.transcribe_and_score
eingebunden: bei einem Befund wird der Round-Trip-Score halbiert -> rot, wird von
"Mangelhafte Clips automatisch neu schneiden" aufgegriffen; modules/reclip.py
nutzt `trim_start_s`/`trim_end_s` zum Abtrimmen.

Schwellen sind Erstwerte, nicht an vielen Daten kalibriert (einstellbar).
"""
import difflib
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import WHISPERX_LANGUAGE
from modules import settings, pause_detect
from modules.torchaudio_compat import ensure_patched as ensure_torchaudio_compat

SR = 16000
ISLAND_MIN_S = 0.12      # kürzere Pegelspitzen am Rand zählen nicht als "Insel"
ISLAND_RATIO = 2.0       # eigentlicher Satz mindestens so viel länger wie die Insel
ANCHOR_MIN_CHARS = 6     # Mindestlänge eines sicheren Treffers Transkript<->Dekodierung
EXTRA_MIN_PROB = 0.4     # mittlere Zeichen-Wahrscheinlichkeit der Extra-Zeichen
VETO_RATIO = 0.6         # Ähnlichkeit Randstück<->Transkript-Rand, ab der es als "echt" gilt
TRIM_KEEP_S = 0.15       # beim Abtrimmen so viel Pause vor/hinter dem Satz behalten

_align = None  # (model, metadata, language, device)
_warned = set()


def _warn_once(key: str, msg: str):
    if key not in _warned:
        _warned.add(key)
        print(msg, flush=True)


# ---------------------------------------------------------------------
# Signal 1: Insel-Check (ohne Modell)
# ---------------------------------------------------------------------

def island_check(env_db: np.ndarray, hop_t: float, rel_db: float, pause_min_s: float, island_max_s: float) -> dict:
    """Sucht eine Sprach-Insel am Anfang und am Ende (siehe Modul-Doku).
    Gibt {'lead': None | dict, 'tail': None | dict} zurück; dict enthält
    island=(start,end), pause=(start,end), trim_to (Zeit, an der abgetrimmt würde)."""
    out = {"lead": None, "tail": None}
    if len(env_db) < 4:
        return out
    thr = float(np.percentile(env_db, 90)) - rel_db
    speech_idx = np.where(env_db >= thr)[0]
    if len(speech_idx) == 0:
        return out
    t_s, t_e = speech_idx[0] * hop_t, (speech_idx[-1] + 1) * hop_t
    pauses = [(a, b) for a, b in pause_detect.detect_pauses(env_db, hop_t, thr, pause_min_s)
              if a > t_s + 0.05 and b < t_e - 0.05]  # nur Pausen ZWISCHEN Sprache
    if not pauses:
        return out
    p = pauses[0]
    isl = (t_s, p[0])
    if (isl[1] - isl[0]) >= ISLAND_MIN_S and (isl[1] - isl[0]) <= island_max_s \
            and (t_e - p[1]) >= ISLAND_RATIO * (isl[1] - isl[0]):
        out["lead"] = {"island": isl, "pause": p, "trim_to": max((p[0] + p[1]) / 2.0, p[1] - TRIM_KEEP_S)}
    p = pauses[-1]
    isl = (p[1], t_e)
    if (isl[1] - isl[0]) >= ISLAND_MIN_S and (isl[1] - isl[0]) <= island_max_s \
            and (p[0] - t_s) >= ISLAND_RATIO * (isl[1] - isl[0]):
        out["tail"] = {"island": isl, "pause": p, "trim_to": min((p[0] + p[1]) / 2.0, p[0] + TRIM_KEEP_S)}
    return out


# ---------------------------------------------------------------------
# Signal 2: CTC-Dekodierung (wav2vec2 aus dem whisperX-Alignment)
# ---------------------------------------------------------------------

def _load_align(language: str, device: str):
    global _align
    if _align is not None and _align[2] == language and _align[3] == device:
        return _align[0], _align[1]
    ensure_torchaudio_compat()
    import whisperx
    model, meta = whisperx.load_align_model(language_code=language, device=device)
    _align = (model, meta, language, device)
    return model, meta


def decode_chars(audio16: np.ndarray, language: str = WHISPERX_LANGUAGE, device: str = "cuda"):
    """Greedy-CTC-Dekodierung. Gibt Liste [(zeichen, start_s, wahrscheinlichkeit)]
    zurück (nur Buchstaben; Leerzeichen/Blanks entfallen)."""
    import torch
    model, meta = _load_align(language, device)
    wf = torch.from_numpy(np.ascontiguousarray(audio16, dtype=np.float32))[None].to(device)
    with torch.inference_mode():
        if meta.get("type") == "torchaudio":
            em, _ = model(wf)
        else:
            em = model(wf).logits
        em = torch.log_softmax(em, dim=-1)[0].cpu().numpy()
    dictionary = meta["dictionary"]
    inv = {v: k for k, v in dictionary.items()}
    blank = 0
    for ch, code in dictionary.items():
        if ch in ("[pad]", "<pad>"):
            blank = code
    frame_dur = (len(audio16) / SR) / max(em.shape[0], 1)
    ids = em.argmax(axis=1)
    probs = np.exp(em.max(axis=1))
    out, prev = [], None
    for t, k in enumerate(ids):
        k = int(k)
        if k != prev and k != blank:
            ch = inv.get(k, "")
            if len(ch) == 1 and ch.isalpha():
                out.append((ch.lower(), t * frame_dur, float(probs[t])))
        prev = k
    return out


def _letters(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalpha())


def decode_extra(decoded, expected_text: str) -> dict:
    """Vergleicht die Dekodierung mit dem Transkript. Gibt zurück:
    {'ok': bool (Anker gefunden), 'extra_lead': n, 'extra_tail': n, 'lead_text', 'tail_text',
     'lead_t' (Zeit des ersten Transkript-Zeichens), 'tail_t' (Ende des letzten), 'dec': str}"""
    A = "".join(c for c, _, _ in decoded)
    B = _letters(expected_text)
    res = {"ok": False, "extra_lead": 0, "extra_tail": 0, "lead_text": "", "tail_text": "",
           "lead_t": None, "tail_t": None, "dec": A}
    if len(A) < ANCHOR_MIN_CHARS or len(B) < ANCHOR_MIN_CHARS:
        return res
    blocks = [b for b in difflib.SequenceMatcher(None, A, B, autojunk=False).get_matching_blocks()
              if b.size >= ANCHOR_MIN_CHARS]
    if not blocks:
        return res
    res["ok"] = True
    first, last = blocks[0], blocks[-1]
    toks = expected_text.split()
    # 0.31.0: Ziffern in den ersten/letzten 3 Wörtern (z.B. "8.45 Uhr.") -> ausgesprochene
    # Zahl ist länger als die Ziffernfolge, der Längenvergleich wäre ein Fehlalarm.
    lead_has_digit = any(c.isdigit() for tok in toks[:3] for c in tok)
    tail_has_digit = any(c.isdigit() for tok in toks[-3:] for c in tok)
    extra_lead = max(0, first.a - first.b)
    a_end, b_end = last.a + last.size, last.b + last.size
    extra_tail = max(0, (len(A) - a_end) - (len(B) - b_end))
    if lead_has_digit:
        extra_lead = 0   # Zahlen werden ausgesprochen dekodiert -> Länge nicht vergleichbar
    if tail_has_digit:
        extra_tail = 0

    def mean_prob(lo, hi):
        ps = [p for _, _, p in decoded[lo:hi]]
        return float(np.mean(ps)) if ps else 0.0

    if extra_lead and mean_prob(0, extra_lead) >= EXTRA_MIN_PROB:
        res["extra_lead"] = extra_lead
        res["lead_text"] = A[:extra_lead]
        res["lead_t"] = decoded[extra_lead][1]
    if extra_tail and mean_prob(len(A) - extra_tail, len(A)) >= EXTRA_MIN_PROB:
        res["extra_tail"] = extra_tail
        res["tail_text"] = A[len(A) - extra_tail:]
        res["tail_t"] = decoded[len(A) - extra_tail][1]
    return res


def _island_text_matches(decoded, expected_text: str, island, lead: bool) -> bool:
    """Veto: entspricht der dekodierte Text der Insel dem Anfang (lead) bzw. Ende
    des Transkripts? Dann ist es ein echter kurzer Satz, kein Extra-Audio."""
    if not decoded:
        return False
    s, e = island
    chars = "".join(c for c, t, _ in decoded if s - 0.1 <= t <= e + 0.1)
    if len(chars) < 2:
        return False
    B = _letters(expected_text)
    ref = B[:len(chars) + 2] if lead else B[-(len(chars) + 2):]
    return difflib.SequenceMatcher(None, chars, ref).ratio() >= VETO_RATIO


# ---------------------------------------------------------------------
# Gesamtcheck
# ---------------------------------------------------------------------

def _load_audio_16k(path: Path) -> np.ndarray:
    import librosa
    audio, sr = sf.read(str(path), always_2d=True)
    audio = audio.mean(axis=1).astype(np.float32)
    if sr != SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    return np.ascontiguousarray(audio)


def evaluate(audio16: np.ndarray, expected_text: str, decoded, rel_db: float, pause_min_s: float,
             island_max_s: float, extra_chars_min: int) -> dict:
    """Auswertung (ohne Modell; `decoded` ist die Dekodierung oder None)."""
    dur = len(audio16) / SR
    env_db, hop_t = pause_detect.envelope_db(audio16, SR)
    isl = island_check(env_db, hop_t, rel_db, pause_min_s, island_max_s)
    dx = decode_extra(decoded, expected_text) if decoded is not None else None

    res = {"dur": dur, "problems": [], "trim_start_s": None, "trim_end_s": None}

    for side, lead in (("lead", True), ("tail", False)):
        info = isl[side]
        name = "Anfang" if lead else "Ende"
        if info is not None and decoded is not None and _island_text_matches(decoded, expected_text, info["island"], lead):
            info = None  # Veto: Randstück ist der Satzanfang/-schluss selbst
        extra = (dx["extra_lead"] if lead else dx["extra_tail"]) if dx and dx["ok"] else 0
        text = (dx["lead_text"] if lead else dx["tail_text"]) if dx else ""
        if info is not None:
            a, b = info["island"]
            res["problems"].append(
                f"Extra-Audio am {name}: kurzes Stück {a:.2f}-{b:.2f} s, danach Pause {info['pause'][0]:.2f}-{info['pause'][1]:.2f} s"
                + (f" (dekodiert: „{text}“)" if text else ""))
            res["trim_start_s" if lead else "trim_end_s"] = info["trim_to"]
        elif extra >= extra_chars_min:
            t = dx["lead_t"] if lead else dx["tail_t"]
            res["problems"].append(f"{extra} zusätzliche Buchstaben am {name} nicht im Transkript: „{text}“ (bei {t:.2f} s)")
    # Dekodier-Zeitpunkt des ersten/letzten Transkript-Zeichens für das Abtrimmen ohne Insel
    if dx and dx["ok"]:
        if res["trim_start_s"] is None and dx["extra_lead"] >= extra_chars_min and decoded:
            res["trim_start_s"] = max(0.0, decoded[dx["extra_lead"]][1] - 0.15)
        if res["trim_end_s"] is None and dx["extra_tail"] >= extra_chars_min and decoded:
            k = len(decoded) - dx["extra_tail"] - 1
            res["trim_end_s"] = min(dur, decoded[k][1] + 0.35) if k >= 0 else None

    def fmt(side):
        i = isl[side]
        return "nein" if i is None else f"ja ({i['island'][0]:.2f}-{i['island'][1]:.2f} s, Pause bis {i['pause'][1] if side == 'lead' else i['pause'][0]:.2f} s)"

    dec = dx["dec"] if dx else None
    res["diag"] = (f"Insel Anfang {fmt('lead')}, Ende {fmt('tail')}; "
                   + ("keine Dekodierung" if dec is None else
                      f"dekodiert {len(dec)} Zeichen, Anfang „{dec[:18]}“, Ende „{dec[-18:]}“, "
                      f"Extra vorn/hinten {dx['extra_lead']}/{dx['extra_tail']}" + ("" if dx["ok"] else " (kein Anker)")))
    return res


def analyze_clip(clip_path: Path, text: str, language: str = WHISPERX_LANGUAGE, device: str = "cuda"):
    """Voller Check eines Clips; None, wenn nicht möglich (Datei/Text fehlt).
    Fällt die Dekodierung aus (Modell nicht ladbar), läuft der Insel-Check allein."""
    if not clip_path.exists() or not (text or "").strip():
        return None
    try:
        audio = _load_audio_16k(clip_path)
    except Exception as e:
        _warn_once("load", f"[ctc] Clip nicht lesbar ({e}) -> übersprungen")
        return None
    decoded = None
    if "decode" not in _warned:
        try:
            decoded = decode_chars(audio, language, device)
        except Exception as e:
            _warn_once("decode", f"[ctc] CTC-Dekodierung nicht möglich ({type(e).__name__}: {e}) "
                                 f"-> nur Insel-Check")
            _warned.add("decode")
    try:
        return evaluate(audio, text, decoded,
                        float(settings.get("CTC_EXTRA_SPEECH_REL_DB")), float(settings.get("CTC_ISLAND_PAUSE_MIN_S")),
                        float(settings.get("CTC_ISLAND_MAX_S")), int(settings.get("CTC_EXTRA_CHARS_MIN")))
    except Exception as e:
        _warn_once("eval", f"[ctc] Auswertung fehlgeschlagen ({type(e).__name__}: {e}) -> übersprungen")
        return None


def check_enabled() -> bool:
    return int(settings.get("CTC_CHECK_ENABLED")) == 1
