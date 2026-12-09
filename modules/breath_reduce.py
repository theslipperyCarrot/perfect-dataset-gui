"""
Atem & Pausen dämpfen (Tab 2, optional, BREATH_REDUCE_DB > 0).

Praxistest 0.24.x: Atemzüge liegen im bearbeiteten Audio in den Pausen, rund
30-50 dB unter der Sprache — pegelmäßig sauber von Sprache trennbar, aber
hörbar, und weder der Round-Trip noch whisperX sehen sie. Statt sie später
einzeln zu suchen, wird jede erkannte PAUSE (siehe pause_detect) um
`atten_db` abgesenkt ("leise ziehen"):
 * Pegel/Zeitachse der Sprache bleiben unverändert — es wird nichts
   herausgeschnitten, alle Zeitstempel stimmen weiter.
 * Die ersten/letzten `keep_s` jeder Pause bleiben unangetastet (Wortausklang
   bzw. weicher Wortanfang), die Absenkung wird mit Cosinus-Rampen ein-/
   ausgeblendet — keine Klicks, kein digitales Null (nur relative Absenkung).
 * Was über der Sprach-Schwelle liegt (lauter als Pause), wird nie angefasst.
Grenzfall: Ein Atemzug, der lauter als die Schwelle (p90 - 25 dB) ist, gilt
als Sprache und bleibt erhalten.
"""
import numpy as np

from modules import pause_detect


def reduce_pauses(audio: np.ndarray, sr: int, atten_db: float, pause_min_s: float = 0.10,
                  keep_s: float = 0.03, ramp_s: float = 0.02):
    """Gibt (neues_audio, anzahl_pausen, summe_pausen_s) zurück."""
    audio = np.asarray(audio, dtype=np.float32)
    if atten_db <= 0 or len(audio) == 0:
        return audio, 0, 0.0
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    env_db, hop_s = pause_detect.envelope_db(mono, sr)
    thr = pause_detect.speech_threshold_db(env_db)
    pauses = pause_detect.detect_pauses(env_db, hop_s, thr, pause_min_s)

    g = 10.0 ** (-atten_db / 20.0)
    gain = np.ones(len(mono), dtype=np.float32)
    n_done, total_s = 0, 0.0
    for a, b in pauses:
        i0 = int((a + keep_s) * sr)
        i1 = int((b - keep_s) * sr)
        if i1 - i0 < 4:
            continue
        n = i1 - i0
        r = min(int(ramp_s * sr), n // 2)
        shape = np.ones(n, dtype=np.float32)
        if r > 0:
            up = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, r))).astype(np.float32)
            shape[:r] = up
            shape[-r:] = up[::-1]
        gain[i0:i1] = 1.0 - (1.0 - g) * shape
        n_done += 1
        total_s += (i1 - i0) / sr
    out = audio * (gain[:, None] if audio.ndim > 1 else gain)
    return out.astype(np.float32), n_done, total_s
