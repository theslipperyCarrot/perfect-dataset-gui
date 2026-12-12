"""
VAD-Segmentierung + Transkription in einem Schritt.

Ablauf pro Datei (aus data/processed):
  1. Silero VAD liefert grobe Sprachintervalle (nur als schneller Vorab-Check,
     ob überhaupt Sprache in der Datei ist).
  2. whisperX transkribiert die gesamte Datei mit Wort-Timestamps.
  3. Clip-Grenzen werden DIREKT aus den Wort-Timestamps gebaut (nicht mehr
     aus groben VAD-Intervallen + nachträglichem Snapping) — eine Grenze ist
     dadurch immer exakt eine Wortgrenze, kann also nie mitten im Wort
     landen. Jede ausreichend große Pause zwischen zwei Wörtern wird als
     Trennstelle genutzt, sobald der Clip schon lang genug ist.
  4. Jeder finale Clip wird als eigene WAV-Datei gespeichert, zusammen
     mit einem manifest.json, das Text + Zeiten + Review-Status je
     Clip enthält (Grundlage für den Review-Tab).

Silero VAD arbeitet nur mit 8/16 kHz -> für die VAD-Analyse wird intern
auf 16 kHz resampled, die eigentlichen Clips werden aber weiterhin aus
dem 22050-Hz-Arbeitsmaterial geschnitten, um keine Qualität zu verlieren.
"""
import gc
import json
import sys
from dataclasses import dataclass, field, asdict, fields as dataclass_fields
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import PROCESSED_DIR, SEGMENTS_DIR, WORKING_SAMPLE_RATE, WHISPERX_MODEL, WHISPERX_LANGUAGE, WHISPERX_COMPUTE_TYPE
from modules import settings
from modules import pause_detect
from modules.text_compare import word_error_rate
from modules.torchaudio_compat import ensure_patched as ensure_torchaudio_compat

VAD_SAMPLE_RATE = 16000
_VAD_START_TOL_S = 0.10

MANIFEST_PATH = SEGMENTS_DIR / "manifest.json"

_silero_model = None
_silero_utils = None
_whisperx_model = None
_whisperx_align_model = None
_whisperx_align_metadata = None
_whisperx_language_loaded = None  # welche Sprache aktuell geladen ist (für Cache-Invalidierung)


@dataclass
class ClipEntry:
    clip_filename: str
    source_file: str
    start_s: float
    end_s: float
    duration_s: float
    text: str
    approved: bool = None  # None = noch nicht reviewed, True/False nach Review-Tab
    id: str = field(default="")
    asr_confidence: float = None  # Round-Trip-Score (0-1, 1=perfekte Übereinstimmung) — siehe modules/roundtrip_check.py; None = noch nicht geprüft
    nisqa_mos: float = None       # NISQA Mean-Opinion-Score (1-5), None = noch nicht bewertet
    rt_sig: str = None            # Fingerabdruck (Text + Clip-Datei) bei der letzten Round-Trip-Bewertung — erkennt geänderte Clips (0.31.3)
    asr_text: str = None          # Text, den die unabhängige Round-Trip-Neu-Transkription gehört hat (Vorschlag für das Transkript in Tab 4); None = noch nicht geprüft


# ---------------------------------------------------------------------
# Modelle laden (lazy, damit die GUI startet ohne dass sofort GPU-Modelle
# geladen werden — erst wenn tatsächlich verarbeitet wird)
# ---------------------------------------------------------------------

def _load_silero():
    global _silero_model, _silero_utils
    if _silero_model is None:
        ensure_torchaudio_compat()
        _silero_model, _silero_utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
    return _silero_model, _silero_utils


def _load_whisperx(device: str = "cuda", language: str = WHISPERX_LANGUAGE):
    global _whisperx_model, _whisperx_align_model, _whisperx_align_metadata, _whisperx_language_loaded
    ensure_torchaudio_compat()
    import whisperx

    if _whisperx_language_loaded != language:
        # Sprache gewechselt -> Cache verwerfen, sonst würde mit dem
        # Modell/Alignment der vorherigen Sprache weitertranskribiert.
        _whisperx_model = None
        _whisperx_align_model = None
        _whisperx_align_metadata = None
        _whisperx_language_loaded = language

    if _whisperx_model is None:
        _whisperx_model = whisperx.load_model(
            WHISPERX_MODEL, device=device, compute_type=WHISPERX_COMPUTE_TYPE,
            language=language,
        )
    if _whisperx_align_model is None:
        _whisperx_align_model, _whisperx_align_metadata = whisperx.load_align_model(
            language_code=language, device=device,
        )
    return _whisperx_model, _whisperx_align_model, _whisperx_align_metadata


# ---------------------------------------------------------------------
# Schritt 1: grobe VAD-Sprachintervalle
# ---------------------------------------------------------------------

def _get_vad_speech_intervals(audio_path: Path) -> list[tuple[float, float]]:
    """Lädt selbst über soundfile/librosa (statt Sileros eigener read_audio()-
    Hilfsfunktion, die intern kaputtes torchaudio nutzt — gleiches Muster wie
    bei Demucs/DeepFilterNet, siehe demucs_separation.py/denoise.py)."""
    model, utils = _load_silero()
    get_speech_timestamps, *_ = utils

    audio, sr = sf.read(str(audio_path), always_2d=True)
    audio = audio.mean(axis=1).astype(np.float32)  # Mono
    if sr != VAD_SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=VAD_SAMPLE_RATE)
    wav = torch.from_numpy(np.ascontiguousarray(audio))

    timestamps = get_speech_timestamps(
        wav, model,
        sampling_rate=VAD_SAMPLE_RATE,
        threshold=settings.get("SILERO_VAD_THRESHOLD"),
    )
    return [(t["start"] / VAD_SAMPLE_RATE, t["end"] / VAD_SAMPLE_RATE) for t in timestamps]


def _clamp_words_to_vad(words: list[dict], intervals: list[tuple[float, float]]) -> list[dict]:
    """Begrenzt jede Wort-Zeitmarke auf das VAD-Sprachintervall, in das ihr
    Wortanfang fällt.

    Grund: whisperX' eigene Wortausrichtung (wav2vec2-basiert) kann bei
    längeren Pausen/Atemgeräuschen erheblich danebenliegen — sie kann das
    letzte Wort vor einer Pause über die komplette Pause hinweg "verschmieren",
    bis weit in den nächsten Sprechabschnitt hinein (Praxisbeispiel: "wollen."
    endete laut whisperX weit hinter der tatsächlichen Pause, inklusive
    Atemgeräusch UND dem ersten Wort des nächsten Satzes). Silero VAD ist rein
    auf Sprache-/Stille-Erkennung spezialisiert (kein Alignment) und deutlich
    zuverlässiger, WO Sprache aufhört — wird hier als unabhängige zweite
    Meinung genutzt, um genau solche Ausreißer zu kappen, statt whisperX'
    Zeitstempeln blind zu vertrauen."""
    if not intervals:
        return words

    clamped = []
    for w in words:
        w = dict(w)  # Kopie, Original-Liste nicht verändern
        interval = None
        for s, e in intervals:
            if s <= w["start"] <= e:
                interval = (s, e)
                break
        if interval is None:
            # Wortanfang fällt in eine VAD-Stille-Lücke -> nächstgelegenes
            # Intervall nehmen statt das Wort ungeprüft zu übernehmen
            interval = min(
                intervals,
                key=lambda iv: min(abs(iv[0] - w["start"]), abs(iv[1] - w["start"])),
            )

        s, e = interval
        if w["end"] > e:
            w["end"] = e
        # Silero setzt den Sprachbeginn bei leisen/weichen Wortanfängen (z.B.
        # "Hallo", "Die") oft etwas zu spät. Ein hartes Kappen des Wortanfangs
        # auf den VAD-Beginn schnitt solche Anfänge ab; deshalb nur noch
        # Ausreißer kappen, die MEHR als _VAD_START_TOL_S vor dem VAD liegen.
        if w["start"] < s - _VAD_START_TOL_S:
            w["start"] = s - _VAD_START_TOL_S
        if w["end"] < w["start"]:  # entarteter Fall nach dem Kappen vermeiden
            w["end"] = w["start"]
        clamped.append(w)
    return clamped


# ---------------------------------------------------------------------
# Schritt 2: Clip-Grenzen DIREKT aus den Wort-Timestamps bauen
# ---------------------------------------------------------------------
# Eine Clip-Grenze ist IMMER eine Wortgrenze, kann also nie mitten im Wort
# landen. Seit 0.24.0 gilt zusätzlich: ein Komma trennt NUR NOCH, wenn dort
# auch eine messbare Pause folgt (COMMA_SPLIT_MIN_GAP_S) — beim schnellen
# Vorlesen wird an Kommas oft gar nicht pausiert, ein Schnitt dort zerlegt
# einen Satz, der als Ganzes noch unter die Maximallänge passt, ohne Not in
# zwei Clips mit fast pausenlosem, schwer sauber schneidbarem Übergang.
# Muss ein Satz wegen der Maximallänge trotzdem geteilt werden, wird
# rückwärts nach der BESTEN Trennstelle im bisherigen Clip gesucht (Komma
# vor beliebigem Wort), statt stur vor dem Wort zu schneiden, das gerade
# nicht mehr hineinpasst.
#
# Rückgabe sind WORT-INDEX-Bereiche (erstes, letztes Wort), keine Zeiten —
# die tatsächlichen Schnittzeiten bestimmt danach _place_boundaries() mit
# Blick ins Audiosignal, und der Clip-Text ergibt sich exakt aus den
# Wörtern des Bereichs (kein Zeit-Toleranzfenster mehr, das Nachbarwörter
# versehentlich mitnehmen oder auslassen konnte).

_SENTENCE_END_CHARS = (".", "!", "?", "…")
_SOFT_BREAK_CHARS = (",", ";", ":")
# Eine Satzgrenze zählt nur dann als gute Trennstelle, wenn dort im AUDIO eine
# echte Pause liegt (0.25.0); sonst bleibt der Satz im selben Clip, solange
# es die Maximallänge erlaubt (Praxistest: "...beschlagnahmt. Das ..." ohne
# nennenswerte Pause, Schnitt dort erzeugte Fragmente/Klicks).
_SENTENCE_MIN_PAUSE_S = 0.08


def _break_tier(word_text: str, gap: float, silence_gap: float, comma_min_gap: float,
                acoustic: bool = False) -> int:
    """Wie gut eignet sich die Stelle NACH diesem Wort als Trennstelle?
    3 = Satzende, 2 = Pause (>= silence_gap) oder Komma mit ausreichender
    Pause, 1.5 = (nur acoustic) kurze echte Pause ohne/mit schwachem Komma,
    1 = letzte Notlösung (Komma ohne Pause; bei acoustic=True auch ein
    Satzende ohne echte Pause), 0 = nein. whisperX hängt Satzzeichen direkt
    ans vorangehende Wort an. `gap` ist bei acoustic=True die im AUDIO
    gemessene Pausenlänge (siehe _acoustic_gap), sonst die whisperX-Lücke."""
    text = word_text.strip()
    if text.endswith(_SENTENCE_END_CHARS):
        if acoustic and gap < _SENTENCE_MIN_PAUSE_S:
            return 1
        return 3
    if gap >= silence_gap:
        return 2
    if text.endswith(_SOFT_BREAK_CHARS):
        if comma_min_gap <= 0 or gap >= comma_min_gap:
            return 2
        return 1.5 if (acoustic and gap >= _SENTENCE_MIN_PAUSE_S) else 1
    # Keine Interpunktion, aber eine echte Pause im Audio: als Notlösung besser
    # als ein Schnitt an einer pausenlosen Naht (0.26.0).
    if acoustic and gap >= _SENTENCE_MIN_PAUSE_S:
        return 1.5
    return 0


def _build_clip_ranges(
    words: list[dict],
    max_duration: float,
    min_duration: float,
    silence_gap: float,
    comma_min_gap: float,
    gap_fn=None,
    max_chars: int = 200,
    hard_after=None,
) -> list[tuple[int, int]]:
    """Wort-Index-Bereiche der Clips. gap_fn(k) -> Pausenlänge (s) im Audio
    zwischen Wort k und k+1 (siehe _acoustic_gap); ohne gap_fn wird die
    whisperX-Lücke verwendet (unzuverlässig, nur Rückfall)."""
    n = len(words)
    if n == 0:
        return []
    acoustic = gap_fn is not None
    # hard_after: Wortindizes k, nach denen IMMER getrennt wird (z.B. fremder
    # Sprecher zwischen Wort k und k+1, seit 0.27.0).
    hard = set(hard_after or ())

    def gap_after(k):
        return gap_fn(k) if acoustic else words[k + 1]["start"] - words[k]["end"]

    # Seit 0.26.0: Sätze werden bis zur Maximallänge GEPACKT. Ein Clip endet am
    # spätesten Satzende (mit echter Pause), das noch hineinpasst; gibt es keins,
    # an der besten Ersatz-Trennstelle (erst Pause/Komma mit Pause, dann echte
    # kurze Pause, zuletzt Komma ohne Pause). Zusammengehörige Sätze landen so in
    # einem Clip statt als zwei Schnipsel (Praxistest 0.25.0: Nr. 30/31, 38/39).
    ranges: list[tuple[int, int]] = []
    i = 0
    while i < n:
        last = i
        chars = len(words[i]["text"].strip())
        while (last + 1 < n and last not in hard
               and words[last + 1]["end"] - words[i]["start"] <= max_duration
               and chars + 1 + len(words[last + 1]["text"].strip()) <= max_chars):
            last += 1
            chars += 1 + len(words[last]["text"].strip())
        if last == n - 1:
            ranges.append((i, n - 1))
            break
        if last in hard:
            ranges.append((i, last))
            i = last + 1
            continue
        cands = [b for b in range(i, last + 1) if words[b]["end"] - words[i]["start"] >= min_duration]
        k = last
        if cands:
            tiers = {b: _break_tier(words[b]["text"], gap_after(b), silence_gap, comma_min_gap, acoustic)
                     for b in cands}
            # keinen zu kurzen Rest (< min_duration) hinterlassen, wenn es anders geht
            ok = [b for b in cands if words[n - 1]["end"] - words[b + 1]["start"] >= min_duration] or cands
            best = max(ok, key=lambda b: (tiers[b], b))
            if tiers[best] > 0:
                k = best
        ranges.append((i, k))
        i = k + 1

    # Zu kurze Clips (Rest am Dateiende o.ä.) mit dem vorherigen zusammenlegen,
    # aber NIEMALS über die Maximallänge hinaus; passt der Rest nicht mehr,
    # wird er unten verworfen (besser ein fehlendes Wort als ein zu langer Clip).
    merged: list[tuple[int, int]] = []
    for a, b in ranges:
        dur = words[b]["end"] - words[a]["start"]
        if merged and dur < min_duration and merged[-1][1] not in hard:
            pa, _pb = merged[-1]
            if words[b]["end"] - words[pa]["start"] <= max_duration:
                merged[-1] = (pa, b)
                continue
        merged.append((a, b))

    return [(a, b) for a, b in merged if words[b]["end"] - words[a]["start"] >= min_duration]


# ---------------------------------------------------------------------
# Schritt 2b: tatsächliche Schnittzeiten aus dem AUDIOSIGNAL bestimmen
# ---------------------------------------------------------------------
# Praxistest 0.24.x (53 Clips, gemessen am bearbeiteten Audio): whisperX-
# Wortanfänge liegen an Satzanfängen im Median 0.09 s, im p90 0.26 s und bis
# zu 0.40 s zu SPÄT; Wortenden sind dagegen brauchbar (Median -0.04 s). Die
# "Lücke" zwischen zwei Wörtern ist deshalb unzuverlässig — an scheinbar
# pausenlosen Nähten lagen 100-200 ms echte Stille, die Clip-Grenze landete
# stattdessen im Wortanfang (Fragmente, Klickton, angeschnittene Wörter).
# Daher (0.25.0) Pausen-ZUERST, Reihenfolge je Naht:
#   1. Liegt in Nähe der Naht eine ECHTE Pause im Audio (>= PAUSE_MIN_S unter
#      der Sprachschwelle, siehe modules/pause_detect.py): beide Clips werden
#      an den Rändern dieser Pause geschnitten (Polster innerhalb der Pause).
#   2. Sonst bei (fast) direkt aneinandergrenzenden Wörtern: gemeinsamer
#      Schnittpunkt am Energie-Minimum VOR dem gemeldeten Folgewort (0.24.2).
#   3. Sonst: Polster, auf die halbe Lücke begrenzt.
# Clip-ANFÄNGE (nach Pause/Dateianfang) werden bis zum Ende der davorliegenden
# echten Pause zurückgezogen (START_EXTEND_MAX_S) — fängt zu spät gemeldete
# Wortanfänge wie "Hallo" (Start 0.28 s zu spät) ab. Kurze Einbrüche mitten
# im Wort (Verschlusslaute) zählen nicht als Pause.

_ZERO_CROSS_RADIUS_S = 0.005
_MIN_WORD_DUR_S = 0.04
# Wie weit vor dem Wortende des linken Clips eine Pause noch zur Naht gehört
# (whisperX-Zeiten sind verspätet); begrenzt durch die Wortdauer.
_PAUSE_SEARCH_BACK_MAX_S = 0.30
_PAUSE_SEARCH_BACK_MIN_S = 0.15
# Kurzer Einbruch (< 150 ms), nach dem das gemeldete Wortende noch > 60 ms später
# liegt = Verschlussphase im Wort, keine Wortgrenze (0.26.2).
_INWORD_DIP_MAX_S = 0.15
_INWORD_TAIL_MIN_S = 0.06


@dataclass
class _BoundaryCtx:
    audio: np.ndarray
    sr: int
    env_db: np.ndarray
    hop_t: float
    thr_db: float
    pad_s: float
    snap_radius_s: float
    extend_max_s: float
    total_s: float
    junction_lead_s: float = 0.0
    start_extend_max_s: float = 0.0
    pause_min_s: float = 0.08
    pauses: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def _make_boundary_ctx(audio: np.ndarray, sr: int, pad_s: float, snap_radius_s: float, extend_max_s: float,
                       junction_lead_s: float = 0.0, start_extend_max_s: float = 0.0,
                       pause_min_s: float = 0.08, breaths=None) -> _BoundaryCtx:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    env_db, hop_t = pause_detect.envelope_db(audio, sr)
    thr_db = pause_detect.speech_threshold_db(env_db)
    if breaths:
        # Erkannte Atemzüge (Respiro) gelten NIE als Sprache: ihr Pegel wird in
        # der Hüllkurve unter die Pausenschwelle gesetzt. Sicherheitsgrenze:
        # nur Frames bis 15 dB über der Schwelle (= Sprachpegel -10 dB) —
        # echte Sprache liegt darüber und wird nie maskiert.
        env_db = env_db.copy()
        for a, b in breaths:
            i0, i1 = max(0, int(a / hop_t)), min(len(env_db), int(b / hop_t) + 1)
            seg = env_db[i0:i1]
            seg[seg <= thr_db + 15.0] = thr_db - 10.0
    return _BoundaryCtx(
        audio=audio, sr=sr, env_db=env_db, hop_t=hop_t, thr_db=thr_db,
        pad_s=pad_s, snap_radius_s=snap_radius_s, extend_max_s=extend_max_s,
        total_s=len(audio) / sr, junction_lead_s=junction_lead_s,
        start_extend_max_s=start_extend_max_s, pause_min_s=pause_min_s,
        pauses=pause_detect.detect_pauses(env_db, hop_t, thr_db, pause_min_s),
    )


def _t2i(ctx: _BoundaryCtx, t: float) -> int:
    return int(min(max(round(t / ctx.hop_t), 0), len(ctx.env_db) - 1))


def _nearest_zero_crossing(ctx: _BoundaryCtx, t: float) -> float:
    """Nächster Nulldurchgang des Signals innerhalb weniger Millisekunden —
    ein Schnitt dort erzeugt keinen Sprung (Klick) im Signal."""
    i0 = int(t * ctx.sr)
    rad = int(_ZERO_CROSS_RADIUS_S * ctx.sr)
    lo = max(0, i0 - rad)
    hi = min(len(ctx.audio) - 1, i0 + rad)
    if hi - lo < 2:
        return t
    seg = ctx.audio[lo:hi + 1]
    sign = np.signbit(seg)
    zc = np.nonzero(sign[:-1] != sign[1:])[0]
    if len(zc) == 0:
        return t
    best = zc[int(np.argmin(np.abs((lo + zc) - i0)))]
    return (lo + int(best)) / ctx.sr


def _extend_while_speech(ctx: _BoundaryCtx, t: float, direction: int, limit_t: float) -> float:
    """Liegt der Schnitt `t` noch mitten in Sprache (Pegel über der Sprach-
    Schwelle), wird er in `direction` (+1 = später, -1 = früher) bis zur
    ersten stillen Stelle verschoben — höchstens extend_max_s und nie über
    `limit_t` hinaus. Ist an `t` schon Stille, bleibt alles unverändert.
    (Für Clip-ENDEN; Anfänge nutzen _extend_to_pause.)"""
    if ctx.extend_max_s <= 0:
        return t
    idx = _t2i(ctx, t)
    limit_idx = _t2i(ctx, limit_t)
    max_steps = int(round(ctx.extend_max_s / ctx.hop_t))
    steps = 0
    while steps < max_steps:
        if ctx.env_db[idx] <= ctx.thr_db:
            break  # Stille erreicht
        nxt = idx + direction
        if nxt < 0 or nxt >= len(ctx.env_db):
            break
        if (direction > 0 and nxt > limit_idx) or (direction < 0 and nxt < limit_idx):
            break
        idx = nxt
        steps += 1
    return idx * ctx.hop_t


def _extend_start_to_pause(ctx: _BoundaryCtx, t: float, limit_t: float) -> float:
    """Zieht einen Clip-ANFANG `t` nach vorn bis zum Beginn der Sprache nach der
    davorliegenden echten Pause (>= pause_min_s unter der Sprachschwelle).
    Kurze Einbrüche mitten im Wort (Verschlusslaute, < pause_min_s) werden
    übersprungen. Rückgabe: Zeit des ersten Sprach-Frames nach der Pause
    (ohne Polster); findet sich innerhalb start_extend_max_s / bis `limit_t`
    keine echte Pause, bleibt `t` unverändert (nie blind in Sprache hinein
    verlängern). Liegt `t` schon in Stille, bleibt `t` ebenfalls."""
    if ctx.start_extend_max_s <= 0:
        return t
    idx = _t2i(ctx, t)
    if ctx.env_db[idx] <= ctx.thr_db:
        return t
    limit_idx = _t2i(ctx, limit_t)
    max_steps = int(round(ctx.start_extend_max_s / ctx.hop_t))
    min_run = max(1, int(round(ctx.pause_min_s / ctx.hop_t)))
    best = idx
    run = 0
    steps = 0
    while steps < max_steps:
        nxt = idx - 1
        if nxt < 0 or nxt < limit_idx:
            break
        idx = nxt
        steps += 1
        if ctx.env_db[idx] > ctx.thr_db:
            best = idx
            run = 0
        else:
            run += 1
            if run >= min_run:
                return best * ctx.hop_t
    return t


def _find_end_pause(ctx: _BoundaryCtx, l_end: float, l_dur: float):
    """Echte Pause (a, b), die an das Ende des letzten Worts des linken Clips
    anschließt, oder None. Wortenden meldet whisperX brauchbar (im Praxistest
    Median -0.04 s, nie mehr als 0.09 s zu früh): die Pause beginnt höchstens
    0.2 s NACH dem gemeldeten Ende und bis zu ~0.3 s davor (begrenzt durch die
    Wortdauer, damit nie ein ganzes Wort abgeschnitten wird). Bei mehreren
    gewinnt die dem gemeldeten Ende nächste."""
    back = min(_PAUSE_SEARCH_BACK_MAX_S, max(_PAUSE_SEARCH_BACK_MIN_S, 0.5 * l_dur + 0.1))
    cands = [(a, b) for a, b in ctx.pauses if l_end - back <= a <= l_end + 0.2]
    if not cands:
        # 0.26.0: whisperX meldet Wortenden vor Atemzügen/Nachklang teils bis
        # ~0.5 s zu spät (Praxistest: 0.47 s) — dann liegt das gemeldete Ende
        # MITTEN in der echten Pause. Plausibel (und deshalb zugelassen), wenn
        # das Ende innerhalb einer Pause liegt, die höchstens 0.8 s davor begann.
        for a, b in ctx.pauses:
            if l_end - 0.8 <= a < l_end - back and l_end <= b + 0.02:
                return (a, b)
        return None
    return min(cands, key=lambda p: abs(p[0] - l_end))


def _find_start_pause(ctx: _BoundaryCtx, r_start: float):
    """Echte Pause (a, b), nach der das erste Wort des rechten Clips beginnt,
    oder None. Anfänge meldet whisperX im Median 0.09 s, im p90 0.26 s und bis
    zu 0.40 s zu SPÄT: die Pause endet deshalb bis zu 0.45 s VOR dem gemeldeten
    Anfang (und höchstens 50 ms dahinter). Bei mehreren gewinnt die späteste,
    also dem Wort nächste. Eine weit davor liegende Pause (unbeschriftetes
    Audio dazwischen) wird nie gewählt."""
    cands = [(a, b) for a, b in ctx.pauses if r_start - ctx.start_extend_max_s - 0.0 <= b <= r_start + 0.05]
    if not cands:
        return None
    return max(cands, key=lambda p: p[1])


# Zwischenstück: liegen zwischen Ende der Pause nach Wort k und Anfang der Pause vor
# Wort k+1 mindestens so viele Sekunden nicht transkribiertes Audio (z.B. Jingle-
# Reste der Musik-Trennung), ist das eine sichere Trennstelle (0.30.1).
_INTERLUDE_MIN_S = 0.5
# Meldet whisperX zwischen zwei Wörtern eine Lücke ab dieser Länge, liegt dort
# keine Sprache (Ausrichtung findet keine Zeichen) -> sichere Trennstelle (0.30.1).
_LONG_WX_GAP_S = 1.0


def _acoustic_gap(ctx: _BoundaryCtx, words: list[dict], k: int) -> float:
    """Länge der echten Pause (s) an der Naht zwischen Wort k und k+1, 0 = keine
    (Ende des linken und Anfang des rechten Worts müssen an DERSELBEN Pause hängen).

    Seit 0.30.1 zusätzlich: liegt dazwischen nicht transkribiertes Audio (zwei
    verschiedene Pausen mit >= 0.5 s Abstand, oder whisperX-Lücke >= 1 s), zählt
    die Stelle ebenfalls als Pause. Praxistest 0.30.0: Nach dem Anreißer-Satz
    folgte Jingle-Rest und dann „Hallo,“; weil dort keine EINE gemeinsame Pause
    gefunden wurde, galt das Satzende nicht als Trennstelle und „Hallo,“ klebte
    am vorherigen Clip."""
    w, nxt = words[k], words[k + 1]
    ep = _find_end_pause(ctx, w["end"], max(w["end"] - w["start"], _MIN_WORD_DUR_S))
    sp = _find_start_pause(ctx, nxt["start"])
    if ep is not None and sp is not None and ep == sp:
        return ep[1] - ep[0]
    if ep is not None and sp is not None and sp[0] - ep[1] >= _INTERLUDE_MIN_S:
        return max(ep[1] - ep[0], sp[1] - sp[0])
    if nxt["start"] - w["end"] >= _LONG_WX_GAP_S:
        known = [q[1] - q[0] for q in (ep, sp) if q is not None]
        return max(known + [0.3])
    return 0.0


def _shared_cut(ctx: _BoundaryCtx, l_end: float, l_dur: float, r_start: float, r_dur: float) -> float:
    """Gemeinsamer Schnittpunkt an einer (fast) pausenlosen Wortnaht OHNE
    erkennbare Pause im Audio.

    Seit 0.24.2 wird NUR VOR dem gemeldeten Anfang des Folgeworts gesucht
    (minus junction_lead_s): whisperX meldet Wortanfänge an solchen Nähten
    systematisch zu spät, und ein Energie-Minimum INNERHALB des Folgeworts
    (z.B. der Verschlusslaut in "hat") wurde in 0.24.1 fälschlich als
    Wortgrenze genommen ("ha|t")."""
    hi = r_start - ctx.junction_lead_s
    if ctx.snap_radius_s <= 0:
        return _nearest_zero_crossing(ctx, min((l_end + r_start) / 2.0, hi))

    r = ctx.snap_radius_s
    lo = max(min(l_end, hi) - r, l_end - 0.5 * max(l_dur, _MIN_WORD_DUR_S))
    if hi <= lo:
        return _nearest_zero_crossing(ctx, (hi + lo) / 2.0)

    i_lo, i_hi = _t2i(ctx, lo), _t2i(ctx, hi)
    if i_hi <= i_lo:
        return _nearest_zero_crossing(ctx, (hi + lo) / 2.0)
    idxs = np.arange(i_lo, i_hi + 1)
    times = idxs * ctx.hop_t
    center = (lo + hi) / 2.0
    # leichte Bevorzugung der Fenstermitte, damit das Minimum nicht ohne Grund wandert
    cost = ctx.env_db[idxs] + 4.0 * np.abs(times - center) / max(r, 0.01)
    c = float(times[int(np.argmin(cost))])
    c = _nearest_zero_crossing(ctx, c)
    ctx.notes.append(f"Naht ohne Pause: Wortende {l_end:.3f} / gemeldeter Anfang Folgewort {r_start:.3f} "
                     f"-> Suchfenster {lo:.3f}-{hi:.3f}, Schnitt {c:.3f}")
    return c


def _cut_after_word_rest(ctx: _BoundaryCtx, l_end: float, pause_end: float, r_start: float) -> float:
    """Schnitt am Wortrest hinter einer Verschlussphase ("beschlagnahm|t") —
    KOMPROMISS seit 0.26.4: Schnitt knapp VOR dem gemeldeten Wortende, an der
    leisesten Stelle in [Wortende - 60 ms, Wortende - 10 ms] (frühestens 40 ms
    nach Pausenende, nie hinter dem gemeldeten Anfang des Folgeworts).

    Hintergrund (Praxistests 0.26.2/0.26.3): Burst/Hauch des "t" und der Beginn
    des nächsten Worts ("Das") berühren sich praktisch; whisperX meldet den
    Wortanfang oft 50-100 ms zu spät. Schnitt früh -> ein Rest des "t" fehlt,
    Schnitt spät -> ein Stück "D" hängt im falschen Clip (und fehlt im
    nächsten). Letzteres ist schlimmer, deshalb lieber früh. Der Round-Trip-
    Check lässt solche Clips rot, zur manuellen Prüfung."""
    hi = min(l_end - 0.01, r_start - 0.02)
    lo = min(max(l_end - 0.06, pause_end + 0.04), hi)
    i_lo, i_hi = _t2i(ctx, lo), _t2i(ctx, hi)
    if i_hi <= i_lo:
        return _nearest_zero_crossing(ctx, lo)
    idxs = np.arange(i_lo, i_hi + 1)
    times = idxs * ctx.hop_t
    cost = ctx.env_db[idxs] + 1.0 * (times - lo) / max(hi - lo, 0.01)  # bei Gleichstand eher früher
    c = float(times[int(np.argmin(cost))])
    return _nearest_zero_crossing(ctx, c)


def _resolve_boundary(ctx: _BoundaryCtx, left, right, adjacent: bool = True):
    """Bestimmt die Schnittzeiten an EINER Nahtstelle.

    left  = (Ende des letzten Worts des linken Clips, dessen Dauer) oder None
    right = (Anfang des ersten Worts des rechten Clips, dessen Dauer) oder None
    adjacent = False, wenn zwischen beiden Wörtern andere (verworfene) Wörter liegen.

    Rückgabe: (Ende des linken Clips | None, Anfang des rechten Clips | None, Modus)
    mit Modus 'pause-audio' (an echter Pause), 'cut' (gemeinsamer Schnitt),
    'pause' (Polster an gemeldeter Lücke) oder 'edge' (Datei-/Fensterrand)."""
    pad = ctx.pad_s
    if left is not None and right is not None:
        l_end, l_dur = left
        r_start, r_dur = right

        end_p = _find_end_pause(ctx, l_end, l_dur)
        start_p = _find_start_pause(ctx, r_start)
        if end_p is not None and start_p is not None and end_p == start_p:
            a, b = end_p
            if (b - a) < _INWORD_DIP_MAX_S and (l_end - b) > _INWORD_TAIL_MIN_S:
                # Kurze "Pause", NACH der das gemeldete Wortende noch deutlich
                # Sprache sieht: Verschlussphase im Wort ("beschlagnahm|t",
                # Praxistest 0.26.0: Clip endete vor dem "t"). Nicht dort
                # schneiden, sondern wie an einer pausenlosen Naht NACH dem
                # Wortrest.
                c = _cut_after_word_rest(ctx, l_end, b, r_start)
                ctx.notes.append(f"Kurze Pause {a:.3f}-{b:.3f} ({(b - a) * 1000:.0f} ms) liegt "
                                 f"{(l_end - b) * 1000:.0f} ms vor dem Wortende {l_end:.3f} (Verschlussphase im "
                                 f"Wort) -> Schnitt stattdessen bei {c:.3f}")
                return c, c, "cut"
            half = (b - a) / 2.0
            e = a + min(pad, half)
            s = b - min(pad, half)
            ctx.notes.append(f"Naht an echter Pause {a:.3f}-{b:.3f} ({(b - a) * 1000:.0f} ms): "
                             f"whisperX Wortende {l_end:.3f} / Anfang {r_start:.3f} -> Ende {e:.3f}, Anfang {s:.3f}")
            return _nearest_zero_crossing(ctx, e), _nearest_zero_crossing(ctx, s), "pause-audio"
        if end_p is not None and start_p is not None:
            # Zwei verschiedene Pausen: dazwischen liegt Audio, das keinem der
            # beiden Clips gehört (nicht transkribiert) — beide Clips enden/
            # beginnen an ihrer eigenen Pause, das Zwischenstück entfällt.
            (a1, b1), (a2, b2) = end_p, start_p
            e = a1 + min(pad, (b1 - a1) / 2.0)
            s = b2 - min(pad, (b2 - a2) / 2.0)
            ctx.notes.append(f"Naht mit Zwischenstück: Ende an Pause {a1:.3f}-{b1:.3f}, Anfang an Pause {a2:.3f}-{b2:.3f} "
                             f"(whisperX Wortende {l_end:.3f} / Anfang {r_start:.3f}) -> Ende {e:.3f}, Anfang {s:.3f}")
            return _nearest_zero_crossing(ctx, e), _nearest_zero_crossing(ctx, s), "pause-audio"
        if start_p is not None and end_p is None and start_p[0] >= l_end - 0.6:
            # Das gemeldete Wortende liegt deutlich HINTER der echten Pause
            # (whisperX-Zeiten sind an Nähten oft um mehr als 0.3 s verspätet):
            # es ist dieselbe Pause, an der auch der rechte Clip beginnt.
            a, b = start_p
            half = (b - a) / 2.0
            e = a + min(pad, half)
            s = b - min(pad, half)
            ctx.notes.append(f"Naht an echter Pause {a:.3f}-{b:.3f} ({(b - a) * 1000:.0f} ms), gemeldetes Wortende "
                             f"{l_end:.3f} liegt dahinter (Anfang {r_start:.3f}) -> Ende {e:.3f}, Anfang {s:.3f}")
            return _nearest_zero_crossing(ctx, e), _nearest_zero_crossing(ctx, s), "pause-audio"
        if end_p is not None or start_p is not None:
            # Nur eine Seite hat eine echte Pause: die andere nach gemeldeter Lücke.
            mid = (l_end + r_start) / 2.0
            if end_p is not None:
                a1, b1 = end_p
                e = a1 + min(pad, (b1 - a1) / 2.0)
                s = max(r_start - pad, min(mid, r_start))
            else:
                a2, b2 = start_p
                s = b2 - min(pad, (b2 - a2) / 2.0)
                e = min(l_end + pad, max(mid, l_end))
                e = _extend_while_speech(ctx, e, +1, max(mid, e))
            if e > s:  # Überlappung vermeiden: die Seite MIT echter Pause gilt
                if start_p is not None:
                    e = s
                else:
                    s = e
            ctx.notes.append(f"Naht: nur eine Seite mit echter Pause (Ende {'ja' if end_p else 'nein'}, "
                             f"Anfang {'ja' if start_p else 'nein'}) -> Ende {e:.3f}, Anfang {s:.3f}")
            return _nearest_zero_crossing(ctx, e), _nearest_zero_crossing(ctx, s), "pause-audio"

        gap = r_start - l_end
        if adjacent and gap < 2.0 * pad:
            c = _shared_cut(ctx, l_end, l_dur, r_start, r_dur)
            return c, c, "cut"
        mid = (l_end + r_start) / 2.0
        e = min(l_end + pad, max(mid, l_end))
        s = max(r_start - pad, min(mid, r_start))
        e = _extend_while_speech(ctx, e, +1, max(mid, e))
        s0 = s
        onset = _extend_start_to_pause(ctx, s, min(mid, s))
        if onset != s0:
            s = max(min(mid, r_start), onset - pad)
        return _nearest_zero_crossing(ctx, e), _nearest_zero_crossing(ctx, s), "pause"

    if right is not None:  # kein linker Nachbar: Datei-/Fensteranfang
        s = max(0.0, right[0] - pad)
        onset = _extend_start_to_pause(ctx, s, 0.0)
        if onset != s:
            s = max(0.0, onset - pad)
        return None, _nearest_zero_crossing(ctx, s), "edge"

    if left is not None:  # kein rechter Nachbar: Datei-/Fensterende
        e = min(ctx.total_s, left[0] + pad)
        e = _extend_while_speech(ctx, e, +1, ctx.total_s)
        return _nearest_zero_crossing(ctx, e), None, "edge"

    return None, None, "edge"


def _place_boundaries(
    ctx: _BoundaryCtx, words: list[dict], ranges: list[tuple[int, int]], hard_after=None,
) -> list[tuple[float, float, str, str]]:
    """Liefert je Wortbereich (start_s, end_s, modus_start, modus_ende)."""
    n = len(ranges)
    starts = [0.0] * n
    ends = [0.0] * n
    mode_s = [""] * n
    mode_e = [""] * n

    def first(i):
        w = words[ranges[i][0]]
        return (w["start"], max(w["end"] - w["start"], _MIN_WORD_DUR_S))

    def last(i):
        w = words[ranges[i][1]]
        return (w["end"], max(w["end"] - w["start"], _MIN_WORD_DUR_S))

    _, starts[0], mode_s[0] = _resolve_boundary(ctx, None, first(0))
    ends[n - 1], _, mode_e[n - 1] = _resolve_boundary(ctx, last(n - 1), None)

    for i in range(n - 1):
        adjacent = ranges[i + 1][0] == ranges[i][1] + 1 and ranges[i][1] not in (hard_after or ())
        e, s, mode = _resolve_boundary(ctx, last(i), first(i + 1), adjacent=adjacent)
        ends[i], starts[i + 1] = e, s
        mode_e[i] = mode_s[i + 1] = mode

    return [(starts[i], ends[i], mode_s[i], mode_e[i]) for i in range(n)]


# ---------------------------------------------------------------------
# Schritt 3: whisperX-Transkription
# ---------------------------------------------------------------------

WHISPER_SAMPLE_RATE = 16000


def _load_audio_for_whisperx(path: Path) -> np.ndarray:
    """Lädt selbst über soundfile/librosa statt whisperx.load_audio() zu nutzen
    — gleiches Muster wie bei Demucs/DeepFilterNet/Silero VAD: die eigene
    Lade-Routine der jeweiligen Bibliothek nutzt oft veraltete torchaudio-APIs
    (hier vermutlich für Metadaten via torchaudio.AudioMetaData), die es in
    aktuellen torchaudio-Versionen nicht mehr gibt. whisperX braucht am Ende
    nur ein float32-Mono-Array bei 16 kHz, das laden wir zuverlässig selbst."""
    audio, sr = sf.read(str(path), always_2d=True)
    audio = audio.mean(axis=1).astype(np.float32)
    if sr != WHISPER_SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=WHISPER_SAMPLE_RATE)
    return np.ascontiguousarray(audio)


def _transcribe_with_words(
    audio_path: Path, device: str = "cuda", language: str = WHISPERX_LANGUAGE, batch_size: int = 8,
) -> list[dict]:
    """Gibt eine flache Liste von Wörtern mit start/end/text zurück.

    batch_size: whisperX verarbeitet mehrere Audio-Chunks gleichzeitig, um
    schneller zu sein — kostet aber proportional mehr VRAM. whisperX' eigener
    Default (32) ist für viele Consumer-GPUs zu hoch, gerade wenn (wie hier)
    parallel noch andere Modelle/Server auf derselben GPU laufen -> "CUDA
    failed with error out of memory" bzw. "batch_size probably too large".
    Einstellbar im Einstellungen-Tab (WHISPERX_BATCH_SIZE)."""
    ensure_torchaudio_compat()
    import whisperx
    model, align_model, align_metadata = _load_whisperx(device=device, language=language)

    audio = _load_audio_for_whisperx(audio_path)
    result = model.transcribe(audio, language=language, batch_size=batch_size)
    aligned = whisperx.align(
        result["segments"], align_model, align_metadata, audio, device=device,
    )

    words = []
    for seg in aligned.get("segments", []):
        for w in seg.get("words", []):
            if "start" in w and "end" in w:
                words.append({
                    "start": w["start"], "end": w["end"], "text": w["word"],
                    "score": w.get("score"),
                })
    return words


def apply_edge_fade(audio: np.ndarray, sr: int, fade_s: float) -> np.ndarray:
    """Cosinus-Fade-in/-out an beiden Rändern (float32, Bereich [-1, 1]).
    Cosinus statt linear: weicherer Übergang ohne Knick an Anfang/Ende der
    Rampe. Arbeitet auf einer Kopie und kürzt die Rampe, wenn der Clip
    kürzer als zwei Rampen ist."""
    out = np.array(audio, dtype=np.float32, copy=True)
    fade_len = min(int(fade_s * sr), len(out) // 2)
    if fade_len > 0:
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_len))).astype(np.float32)
        out[:fade_len] *= ramp
        out[-fade_len:] *= ramp[::-1]
    return out


def _trim_and_fade(clip_audio: np.ndarray, sr: int, top_db: float, max_trim_s: float, fade_s: float) -> np.ndarray:
    """Schneidet Stille an den Rändern ab und legt einen kurzen Fade-in/-out
    darüber, um Klick-/Atem-Reste an Clip-Grenzen zu vermeiden.

    librosa.effects.trim() bewertet Lautstärke relativ zum LAUTESTEN Punkt im
    gesamten Clip. Ein leises, kurzes Wort direkt am Rand (z.B. ein
    unbetontes "Sie") kann dadurch fälschlich als Stille erkannt und komplett
    weggeschnitten werden, wenn es deutlich leiser ist als der Rest des Clips.
    Da die Clip-Grenzen ohnehin bereits exakt auf Wort-Timestamps sitzen
    (siehe _build_clips_from_words) und zusätzlich ein Sicherheitspolster
    haben (WORD_BOUNDARY_PAD_S), gibt es kaum echte Stille zum Wegschneiden —
    daher wird pro Rand höchstens max_trim_s weggeschnitten, egal was librosa
    vorschlägt. Das reicht für Atem-/Klick-Reste, kann aber nie ein ganzes
    Wort verschlucken.
    """
    if len(clip_audio) == 0:
        return clip_audio

    _, index = librosa.effects.trim(clip_audio, top_db=top_db)
    max_trim = int(max_trim_s * sr)
    start_idx = min(int(index[0]), max_trim)
    end_idx = max(int(index[1]), len(clip_audio) - max_trim)
    trimmed = clip_audio[start_idx:end_idx]
    if len(trimmed) == 0:
        trimmed = clip_audio  # komplett unter der Schwelle -> lieber nichts wegschneiden

    return apply_edge_fade(trimmed, sr, fade_s)


def _find_best_matching_span(words: list[dict], expected_text: str):
    """Durchsucht `words` (Wort-Zeitstempel aus einem ERWEITERTEN Zeitfenster,
    siehe reclip_entry) nach der zusammenhängenden Wortfolge, die am besten
    zu `expected_text` passt (niedrigste Wort-Fehlerrate). Statt blind der
    ERSTEN Ausrichtung zu vertrauen (das war das ursprüngliche Problem),
    probiert diese Suche gezielt Fenstergrößen nahe der erwarteten Wortzahl
    durch — bei typischen Clip-Längen (wenige bis ein paar Dutzend Wörter im
    erweiterten Suchfenster) ist das schnell genug für eine einfache
    Brute-Force-Suche.

    Gibt (start_s, end_s, restfehler_wer, erstes_wort_idx, wort_idx_ende_exklusiv)
    der besten Übereinstimmung zurück, oder None, falls `words` leer ist."""
    if not words:
        return None

    expected_word_count = len([w for w in expected_text.split() if w.strip()])
    if expected_word_count == 0:
        return None

    n = len(words)
    min_len = max(1, expected_word_count - 2)
    max_len = min(n, expected_word_count + 3)

    best = None  # (wer, i, j)
    for length in range(min_len, max_len + 1):
        for i in range(0, n - length + 1):
            j = i + length
            span_text = " ".join(w["text"] for w in words[i:j])
            wer = word_error_rate(expected_text, span_text)
            if best is None or wer < best[0]:
                best = (wer, i, j)
            if wer == 0.0:
                break  # exakter Treffer -> keine bessere Übereinstimmung mehr möglich
        if best is not None and best[0] == 0.0:
            break

    if best is None:
        return None
    wer, i, j = best
    return words[i]["start"], words[j - 1]["end"], wer, i, j


def reclip_entry(
    entry: "ClipEntry", window_start: float, window_end: float,
    device: str = "cuda", language: str = WHISPERX_LANGUAGE, pad_s: float = None,
):
    """Versucht, EINEN einzelnen Clip anhand eines erweiterten Zeitfensters
    aus der Quelldatei neu zu schneiden.

    Grund: Fehlt am Rand ein Wort, ist die fehlende Audio-Information im
    bereits geschnittenen Clip unwiederbringlich weg — dafür muss auf die
    Original-Quelldatei (data/processed) zurückgegriffen werden, mit mehr
    Kontext als beim ursprünglichen Tab-3-Durchlauf.

    Transkribiert+richtet NUR das übergebene Zeitfenster aus (nicht die
    ganze Datei — schnell), kappt die Wort-Zeitstempel wie gewohnt auf
    VAD-Intervalle (_clamp_words_to_vad), und sucht darin per
    _find_best_matching_span die Wortfolge, die dem erwarteten Text am
    nächsten kommt — statt wie beim ersten Durchlauf blind der Ausrichtung
    zu vertrauen.

    Schreibt NOCH NICHTS auf die Platte und verändert `entry` nicht — das
    übernimmt der Aufrufer (modules/reclip.py) erst nach erfolgreicher
    Round-Trip-Verifikation, mit der Möglichkeit, bei einem schlechteren
    Ergebnis auf das Original zurückzufallen.

    Gibt (erfolg, neuer_start_s, neuer_end_s, restfehler_wer) zurück, oder
    (False, None, None, None) bei einem Problem (Quelldatei fehlt, kein
    Fenster, keine Wörter erkannt)."""
    if pad_s is None:
        pad_s = settings.get("WORD_BOUNDARY_PAD_S")

    source_path = PROCESSED_DIR / entry.source_file
    if not source_path.exists():
        return False, None, None, None

    audio, sr = sf.read(str(source_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    total_duration = len(audio) / sr

    window_start = max(0.0, window_start)
    window_end = min(total_duration, window_end)
    if window_end <= window_start:
        return False, None, None, None

    window_audio = audio[int(window_start * sr):int(window_end * sr)]

    tmp_dir = PROCESSED_DIR / "_reclip_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / f"{entry.id}_window.wav"
    try:
        sf.write(str(tmp_path), window_audio, sr, subtype="PCM_16")

        words = _transcribe_with_words(
            tmp_path, device=device, language=language,
            batch_size=int(settings.get("WHISPERX_BATCH_SIZE")),
        )
        if not words:
            return False, None, None, None

        vad_intervals = _get_vad_speech_intervals(tmp_path)
        words = _clamp_words_to_vad(words, vad_intervals)

        match = _find_best_matching_span(words, entry.text)
        if match is None:
            return False, None, None, None
        rel_start, rel_end, wer, wi, wj = match

        # Schnittzeiten mit derselben Logik wie in Tab 3 (siehe
        # _resolve_boundary): gemeinsamer Schnitt an pausenlosen Wortnähten
        # statt festem Polster, das Fragmente des Nachbarworts mitnimmt.
        # Die tatsächlichen Nachbarwörter im erweiterten Fenster sind hier
        # bekannt und werden als linker/rechter Nachbar mitgegeben.
        ctx = _make_boundary_ctx(
            window_audio, sr, pad_s,
            settings.get("ENERGY_SNAP_RADIUS_S"), settings.get("BOUNDARY_EXTEND_MAX_S"),
            settings.get("JUNCTION_START_LEAD_S"), settings.get("START_EXTEND_MAX_S"),
            settings.get("PAUSE_MIN_S"),
            breaths=_detect_breaths(window_audio, sr),
        )

        def _w_start(idx):
            return (words[idx]["start"], max(words[idx]["end"] - words[idx]["start"], _MIN_WORD_DUR_S))

        def _w_end(idx):
            return (words[idx]["end"], max(words[idx]["end"] - words[idx]["start"], _MIN_WORD_DUR_S))

        left = _w_end(wi - 1) if wi > 0 else None
        _, rel_new_start, mode_s = _resolve_boundary(ctx, left, _w_start(wi))
        right = _w_start(wj) if wj < len(words) else None
        rel_new_end, _, mode_e = _resolve_boundary(ctx, _w_end(wj - 1), right)

        new_start = window_start + max(0.0, rel_new_start)
        new_end = min(window_end, window_start + rel_new_end)
        print(f"[reclip] {entry.id}: Treffer-WER {wer:.2f} (Wörter {wi}-{wj - 1} von {len(words)} im Fenster), "
              f"Grenzen {entry.start_s:.2f}-{entry.end_s:.2f} -> {new_start:.2f}-{new_end:.2f} "
              f"(Start: {mode_s}, Ende: {mode_e})", flush=True)

        return True, new_start, new_end, wer
    finally:
        tmp_path.unlink(missing_ok=True)


def extract_clip_audio(source_path: Path, start_s: float, end_s: float) -> tuple:
    """Schneidet [start_s, end_s] aus der Quelldatei, resampled auf
    WORKING_SAMPLE_RATE falls nötig, wendet Rand-Trim + Fade an (gleiche
    Nachbearbeitung wie process_file()). Gibt (audio_float32, sr) zurück —
    schreibt noch nichts. Für modules/reclip.py (Neu-Zuschnitt bestehender
    Clips mit erweitertem Zeitfenster aus der Quelldatei)."""
    audio, sr = sf.read(str(source_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != WORKING_SAMPLE_RATE:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=WORKING_SAMPLE_RATE)
        sr = WORKING_SAMPLE_RATE

    start_sample = max(0, int(start_s * sr))
    end_sample = min(len(audio), int(end_s * sr))
    if settings.get("BREATH_REDUCE_DB") > 0:
        # Atem im Ausschnitt absenken; ±1 s Kontext für die Erkennung
        ctx_n = int(1.0 * sr)
        lo = max(0, start_sample - ctx_n)
        hi = min(len(audio), end_sample + ctx_n)
        win = np.asarray(audio[lo:hi], dtype=np.float32)
        win = _apply_breath_reduction(win, sr, _detect_breaths(win, sr))
        clip_audio = np.asarray(win[start_sample - lo:end_sample - lo], dtype=np.float32)
    else:
        clip_audio = np.asarray(audio[start_sample:end_sample], dtype=np.float32)

    top_db = settings.get("SILENCE_TRIM_TOP_DB")
    max_trim_s = settings.get("SILENCE_TRIM_MAX_S")
    fade_s = settings.get("FADE_DURATION_S")
    clip_audio = _trim_and_fade(clip_audio, sr, top_db, max_trim_s, fade_s)
    return clip_audio, sr


# ---------------------------------------------------------------------
# Öffentliche Hauptfunktion
# ---------------------------------------------------------------------

def _detect_breaths(audio: np.ndarray, sr: int):
    from modules import breath_detect
    return breath_detect.detect_safe(audio, sr)


def _apply_breath_reduction(audio: np.ndarray, sr: int, breaths):
    atten_db = settings.get("BREATH_REDUCE_DB")
    if atten_db <= 0 or not breaths:
        return audio
    from modules.breath_reduce import reduce_breaths
    out, n, total_s, mode = reduce_breaths(audio, sr, atten_db, breaths, room_tone=bool(settings.get("BREATH_ROOMTONE")))
    print(f"[segment] Atem im Clip-Audio: {n} Atemzüge ({total_s:.1f}s) {mode}", flush=True)
    return out


def _drop_foreign_words(words: list[dict], foreign: list[tuple[float, float]]):
    """Entfernt Wörter, deren Mitte in einem fremden Abschnitt liegt (Sprecher-
    Auswahl, Tab 2b). Gibt (Wörter, hard_after) zurück: Wortindizes k, nach denen
    getrennt werden MUSS, weil zwischen Wort k und k+1 fremde Sprache liegt."""
    kept = [w for w in words
            if not any(fs <= (w["start"] + w["end"]) / 2.0 <= fe for fs, fe in foreign)]
    hard = set()
    for k in range(len(kept) - 1):
        a, b = kept[k]["end"], kept[k + 1]["start"]
        if any(fs < b and fe > a for fs, fe in foreign):
            hard.add(k)
    return kept, hard


def _clamp_to_foreign(start: float, end: float, first_start: float, foreign: list[tuple[float, float]]):
    """Schneidet einen Clip von fremden Abschnitten frei: liegt der fremde
    Abschnitt vor dem ersten Wort des Clips, rückt der Anfang dahinter, sonst
    das Ende davor."""
    for fs, fe in foreign:
        if fe <= start or fs >= end:
            continue
        if (fs + fe) / 2.0 <= first_start:
            start = max(start, fe)
        else:
            end = min(end, fs)
    return start, end


def process_file(processed_path: Path, device: str = "cuda", language: str = WHISPERX_LANGUAGE) -> list[ClipEntry]:
    intervals = _get_vad_speech_intervals(processed_path)
    print(f"[segment] {processed_path.name}: {len(intervals)} VAD-Sprachintervall(e) gefunden")
    if not intervals:
        print(f"[segment] {processed_path.name}: keine Sprache erkannt -> 0 Clips")
        return []

    words = _transcribe_with_words(
        processed_path, device=device, language=language,
        batch_size=int(settings.get("WHISPERX_BATCH_SIZE")),
    )
    if not words:
        print(f"[segment] {processed_path.name}: whisperX lieferte keine Wörter -> 0 Clips")
        return []
    words = _clamp_words_to_vad(words, intervals)

    # Sprecher-Auswahl (Tab 2b): Wörter fremder Sprecher entfallen, an den
    # Stellen wird erzwungen getrennt. Ohne bestätigte Auswahl: unverändert.
    foreign = []
    hard_after = set()
    try:
        from modules import speaker_select
        foreign = speaker_select.foreign_for_file(processed_path.name)
    except Exception as e:
        print(f"[segment] {processed_path.name}: Sprecher-Auswahl nicht lesbar ({e}) -> ignoriert", flush=True)
    if foreign:
        n_before = len(words)
        words, hard_after = _drop_foreign_words(words, foreign)
        print(f"[segment] {processed_path.name}: Auslassen aktiv (fremde Sprecher): {len(foreign)} Abschnitt(e) "
              f"({sum(e - s for s, e in foreign):.1f} s), {n_before - len(words)} Wort/Wörter entfallen, "
              f"{len(hard_after)} erzwungene Trennstelle(n)", flush=True)
        if not words:
            print(f"[segment] {processed_path.name}: nach der Sprecher-Auswahl keine Wörter -> 0 Clips")
            return []

    max_duration = settings.get("MAX_CLIP_DURATION_S")
    min_duration = settings.get("MIN_CLIP_DURATION_S")
    silence_gap = settings.get("MIN_SILENCE_GAP_S")
    comma_min_gap = settings.get("COMMA_SPLIT_MIN_GAP_S")
    pad_s = settings.get("WORD_BOUNDARY_PAD_S")

    # Audio laden (voller Arbeitsstandard, nicht die 16kHz-VAD-Kopie)
    audio, sr = sf.read(str(processed_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != WORKING_SAMPLE_RATE:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=WORKING_SAMPLE_RATE)
        sr = WORKING_SAMPLE_RATE

    top_db = settings.get("SILENCE_TRIM_TOP_DB")
    max_trim_s = settings.get("SILENCE_TRIM_MAX_S")
    fade_s = settings.get("FADE_DURATION_S")

    # Atemzüge (Respiro-en): in der Pausenerkennung nie als Sprache werten und,
    # falls BREATH_REDUCE_DB > 0, im Zuschnitt-Audio absenken (auch für Dateien,
    # die in Tab 2 noch ohne Atem-Behandlung liefen).
    breaths = _detect_breaths(audio, sr)
    print(f"[segment] {processed_path.name}: Atem: Schwelle {settings.get('BREATH_DETECT_THRESHOLD')}, "
          f"min. {settings.get('BREATH_MIN_S')}s, Absenkung {settings.get('BREATH_REDUCE_DB')} dB"
          f"{' (Raumton)' if settings.get('BREATH_ROOMTONE') else ''}; {len(breaths)} Atemzug/-züge erkannt: "
          + ", ".join(f"{a:.1f}-{b:.1f}" for a, b in breaths[:80]) + (" …" if len(breaths) > 80 else ""), flush=True)

    # Pausen aus dem AUDIO (nicht aus den whisperX-Lücken, die an Wortnähten
    # um 0.1-0.4 s verspätet sind) entscheiden, wo Clips getrennt werden.
    ctx = _make_boundary_ctx(
        audio, sr, pad_s, settings.get("ENERGY_SNAP_RADIUS_S"), settings.get("BOUNDARY_EXTEND_MAX_S"),
        settings.get("JUNCTION_START_LEAD_S"), settings.get("START_EXTEND_MAX_S"), settings.get("PAUSE_MIN_S"),
        breaths=breaths,
    )
    print(f"[segment] {processed_path.name}: {len(ctx.pauses)} echte Pause(n) >= {settings.get('PAUSE_MIN_S') * 1000:.0f} ms im Audio "
          f"(Sprachschwelle {ctx.thr_db:.0f} dB)", flush=True)
    ranges = _build_clip_ranges(
        words, max_duration, min_duration, silence_gap, comma_min_gap,
        gap_fn=lambda k: _acoustic_gap(ctx, words, k), hard_after=hard_after,
    )
    print(f"[segment] {processed_path.name}: {len(ranges)} Clip(s) aus Wort-Timestamps "
          f"gebaut (max. {max_duration}s, min. {min_duration}s)")
    if not ranges:
        return []

    placed = _place_boundaries(ctx, words, ranges, hard_after=hard_after)
    for note in ctx.notes:
        print(f"[segment] {note}")

    # Erst NACH der Grenzsuche absenken (die Suche nutzt das Original-Audio,
    # die Clips das bearbeitete).
    audio = _apply_breath_reduction(audio, sr, breaths)

    entries = []
    for idx, ((a, b), (start, end, mode_s, mode_e)) in enumerate(zip(ranges, placed)):
        if foreign:
            c_start, c_end = _clamp_to_foreign(start, end, words[a]["start"], foreign)
            if c_end - c_start > 0.2 and (c_start != start or c_end != end):
                print(f"[segment] {processed_path.stem}_{idx:03d}: an fremden Abschnitt angepasst "
                      f"({start:.2f}-{end:.2f} -> {c_start:.2f}-{c_end:.2f})", flush=True)
                start, end = c_start, c_end
        start_sample = max(0, int(start * sr))
        end_sample = min(len(audio), int(end * sr))
        clip_audio = audio[start_sample:end_sample]
        clip_audio = _trim_and_fade(np.asarray(clip_audio, dtype=np.float32), sr, top_db, max_trim_s, fade_s)

        clip_id = f"{processed_path.stem}_{idx:03d}"
        clip_filename = f"{clip_id}.wav"
        clip_path = SEGMENTS_DIR / clip_filename
        sf.write(str(clip_path), clip_audio, sr, subtype="PCM_16")

        # Text exakt aus den Wörtern des Bereichs (nicht per Zeitfenster-Toleranz)
        text = " ".join(w["text"].strip() for w in words[a:b + 1]).strip()

        # Diagnose: rohe Wortzeiten vs. tatsächlicher Schnitt (hilft bei der
        # Ursachensuche, falls ein Clip trotzdem falsch geschnitten wurde)
        print(f"[segment] {clip_id}: Wörter {words[a]['start']:.2f}-{words[b]['end']:.2f}s -> "
              f"Schnitt {start:.2f}-{end:.2f}s (Start: {mode_s}, Ende: {mode_e})")

        entries.append(ClipEntry(
            id=clip_id,
            clip_filename=clip_filename,
            source_file=processed_path.name,
            start_s=round(start, 3),
            end_s=round(end, 3),
            duration_s=round(len(clip_audio) / sr, 3),
            text=text,
        ))

    entries = _discard_music_clips(processed_path, entries)
    return entries


def _discard_music_clips(processed_path: Path, entries: list) -> list:
    """Musik-Markierung (0.31.3). Modus "herausschneiden": Clips mit Musik werden gleich
    verworfen (Clip-Datei gelöscht). Modus "herausrechnen": nur Logzeile, Markierung in Tab 4."""
    from modules import music_detect
    meas = music_detect.load_measure(processed_path.name)
    if not meas or not entries:
        return entries
    cut = meas.get("mode") == "cut"
    kept, marked = [], 0
    for e in entries:
        frac = music_detect.clip_fraction(processed_path.name, e.start_s, e.end_s)
        if music_detect.is_music(frac):
            marked += 1
            if cut:
                (SEGMENTS_DIR / e.clip_filename).unlink(missing_ok=True)
                print(f"[music] {e.id}: verworfen (♪ {frac * 100:.0f}% der Fenster mit Musik, {e.start_s:.1f}-{e.end_s:.1f} s)", flush=True)
                continue
        kept.append(e)
    print(f"[music] {processed_path.name}: {marked} von {len(entries)} Clip(s) mit Musik"
          + (" -> verworfen" if cut else " (nur markiert, siehe Spalte ♪ in Tab 4)"), flush=True)
    return kept


def _release_whisperx():
    """whisperX-Modelle nach dem kompletten Tab-3-Lauf (alle Dateien) aus dem
    GPU-Speicher entfernen, statt sie dauerhaft resident zu halten.

    Grund: whisperX (besonders large-v3) ist selbst groß, läuft im GLEICHEN
    Prozess wie ein danach evtl. erneut genutztes Demucs (Tab 2) — ohne
    Freigabe würde ein dauerhaft gecachtes whisperX-Modell dort unnötig VRAM
    blockieren. Gleiches Prinzip wie bei Demucs/UVR (siehe
    modules/demucs_separation.py, separator_server/serve_separator.py)."""
    global _whisperx_model, _whisperx_align_model, _whisperx_align_metadata, _whisperx_language_loaded
    _whisperx_model = None
    _whisperx_align_model = None
    _whisperx_align_metadata = None
    _whisperx_language_loaded = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def process_all(
    device: str = "cuda", language: str = WHISPERX_LANGUAGE, progress_cb=None,
) -> tuple[list[ClipEntry], list[str]]:
    """progress_cb(index_1_based, total, filename) wird nach jeder Quelldatei aufgerufen.

    Das Manifest wird nach JEDER Quelldatei neu geschrieben (nicht erst am Ende
    des kompletten Batches), damit bei einem Abbruch mittendrin (GPU-OOM,
    Absturz, Server-Kill) nicht die Transkription aller bereits fertig
    verarbeiteten Dateien verloren geht — nur die noch offenen Dateien fehlen
    dann im Manifest, nicht der ganze Lauf. Schlägt eine einzelne Datei fehl,
    bricht das außerdem nicht den kompletten Batch ab: der Fehler wird geloggt,
    das Manifest bleibt auf dem letzten guten Stand, und die übrigen Dateien
    werden trotzdem weiterverarbeitet.

    Rückgabe: (entries, skipped_filenames) — skipped_filenames listet Dateien,
    die wegen eines Fehlers übersprungen wurden (leer im Normalfall).
    """
    from modules import pdg_log
    print(pdg_log.settings_line("segmentation"), flush=True)
    processed_files = sorted(PROCESSED_DIR.glob("*.wav"))
    all_entries: list[ClipEntry] = []
    skipped: list[str] = []
    total = len(processed_files)
    try:
        for i, f in enumerate(processed_files, start=1):
            try:
                all_entries.extend(process_file(f, device=device, language=language))
            except Exception as e:
                print(f"[segment] {f.name}: Fehler bei der Verarbeitung, Datei wird übersprungen: {e}")
                skipped.append(f.name)
            else:
                save_manifest(all_entries)
            if progress_cb:
                progress_cb(i, total, f.name)
    finally:
        _release_whisperx()

    return all_entries, skipped


def save_manifest(entries: list[ClipEntry]):
    with open(MANIFEST_PATH, "w", encoding="utf-8") as fh:
        json.dump([asdict(e) for e in entries], fh, ensure_ascii=False, indent=2)


def load_manifest() -> list[ClipEntry]:
    if not MANIFEST_PATH.exists():
        return []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    # Nur bekannte Felder übernehmen -> ein altes manifest.json mit
    # inzwischen entfernten Feldern (z.B. Umbenennungen bei Weiterentwicklung
    # der GUI) führt nicht zu einem Fehler beim Laden, sondern wird einfach
    # mit den aktuellen Feld-Defaults ergänzt.
    valid_fields = {f.name for f in dataclass_fields(ClipEntry)}
    return [ClipEntry(**{k: v for k, v in r.items() if k in valid_fields}) for r in raw]


if __name__ == "__main__":
    # Erlaubt, process_all() als EIGENSTÄNDIGEN Subprozess zu starten (siehe
    # app.py, handle_segment_and_transcribe). Grund: whisperX läuft intern
    # über CTranslate2 (faster-whisper) statt reinem PyTorch — dessen
    # GPU-Speicher wird von torch.cuda.empty_cache() NICHT erfasst, ein rein
    # python-seitiges "Referenz auf None setzen + gc.collect()" reicht hier
    # anders als bei Demucs nicht zuverlässig aus (siehe _release_whisperx()
    # oben, das half nur teilweise). Ein eigener Prozess garantiert dagegen
    # beim Beenden die vollständige Freigabe durch das Betriebssystem, egal
    # was CTranslate2/pyannote intern an Speicher gecacht halten.
    #
    # batch_size wird bewusst NICHT als CLI-Argument übergeben, sondern kommt
    # (wie beim In-Prozess-Aufruf auch) aus settings.get() zur Laufzeit —
    # der Subprozess liest dieselbe settings.json und bekommt so automatisch
    # den aktuellen Stand, ohne Extra-Parameter.
    import argparse

    parser = argparse.ArgumentParser(description="whisperX-Segmentierung als eigenständiger Prozess")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--language", default=WHISPERX_LANGUAGE)
    args = parser.parse_args()

    def _cli_progress_cb(i, total, filename):
        # Eigenes, klar erkennbares Präfix, damit der Elternprozess (app.py)
        # diese Zeile zuverlässig von den normalen [segment]-Logmeldungen
        # unterscheiden kann.
        print(f"PDG_PROGRESS {i} {total} {filename}", flush=True)

    _entries, _skipped = process_all(device=args.device, language=args.language, progress_cb=_cli_progress_cb)
    print(f"PDG_DONE {len(_entries)} {json.dumps(_skipped, ensure_ascii=False)}", flush=True)
