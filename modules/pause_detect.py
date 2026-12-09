"""
Akustische Pausenerkennung (Pegelhüllkurve), gemeinsam genutzt von
 * modules/segment_and_transcribe.py (Clip-Grenzen an ECHTEN Pausen) und
 * modules/breath_reduce.py (Atem/Pausen dämpfen in Tab 2).

Hintergrund (Praxistest 0.24.x): whisperX-Wortzeiten sind an Wortnähten
typischerweise 0.1-0.4 s zu SPÄT (Median +0.09 s, p90 +0.26 s, max +0.40 s
an Satzanfängen), die gemeldete "Lücke" zwischen zwei Wörtern sagt deshalb
nichts darüber, ob dort wirklich eine Pause ist — im bearbeiteten Audio lagen
an scheinbar pausenlosen Nähten 100-200 ms echte Stille. Reine Numpy-/librosa-
Funktionen (kein torch), damit sie auch im Haupt-venv ohne GPU-Modelle laufen.
"""
import numpy as np
import librosa

ENV_FRAME_S = 0.02
ENV_HOP_S = 0.005
# Frames höchstens so viel dB leiser als das 90. Perzentil der Hüllkurve
# gelten noch als "Sprache"; alles darunter ist Pause (Stille, Raumton, Atem).
SPEECH_LEVEL_DB = 25.0


def envelope_db(audio: np.ndarray, sr: int):
    """Kurzzeit-Pegel in dB (20-ms-Fenster, 5-ms-Hop, 3-Frame-Glättung).
    Gibt (env_db, hop_s) zurück; Frame k liegt bei k * hop_s."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    frame = max(1, int(ENV_FRAME_S * sr))
    hop = max(1, int(ENV_HOP_S * sr))
    if len(audio) >= frame:
        rms = librosa.feature.rms(y=audio, frame_length=frame, hop_length=hop, center=True)[0]
        env_db = 20.0 * np.log10(rms + 1e-8)
        if len(env_db) >= 3:
            env_db = np.convolve(env_db, np.ones(3) / 3.0, mode="same")
    else:
        env_db = np.full(1, -160.0)
    return env_db, hop / sr


def speech_threshold_db(env_db: np.ndarray) -> float:
    return float(np.percentile(env_db, 90)) - SPEECH_LEVEL_DB


def detect_pauses(env_db: np.ndarray, hop_s: float, thr_db: float, min_s: float):
    """Alle zusammenhängenden Läufe unter `thr_db`, die mindestens `min_s`
    lang sind, als Liste von (start_s, ende_s). Kurze Einbrüche (z.B.
    Verschlusslaute) zählen nicht als Pause."""
    below = env_db < thr_db
    min_n = max(1, int(round(min_s / hop_s)))
    pauses = []
    n = len(below)
    i = 0
    while i < n:
        if below[i]:
            j = i
            while j < n and below[j]:
                j += 1
            if j - i >= min_n:
                pauses.append((i * hop_s, j * hop_s))
            i = j
        else:
            i += 1
    return pauses
