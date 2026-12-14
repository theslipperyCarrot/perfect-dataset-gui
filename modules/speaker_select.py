"""
Sprecher-Auswahl (seit 0.27.0): findet in einer bereinigten Aufnahme die
verschiedenen Stimmen und lässt den Nutzer die Zielstimme wählen. Abschnitte
anderer Sprecher ("fremd") werden in Tab 3 nicht in Clips geschnitten.

Ablauf
 1. Die Aufnahme (Arbeitsstandard, Mono) wird auf 16 kHz gebracht und in
    überlappende Fenster (SPEAKER_WINDOW_S, Schritt SPEAKER_HOP_S) geteilt.
    Fenster ohne genug Sprache (Pausen) werden übersprungen.
 2. Pro Fenster ein Stimm-Fingerabdruck: ECAPA-TDNN von speechbrain
    (speechbrain/spkrec-ecapa-voxceleb, öffentlich, kein Token; Download beim
    ersten Gebrauch nach models/). speechbrain kommt mit whisperX/pyannote ins
    Haupt-venv.
 3. Gruppieren (hierarchisch, mittlere Verknüpfung, Kosinus-Abstand
    SPEAKER_CLUSTER_DIST); die Gruppen werden nach Sprechdauer sortiert
    (Gruppe 1 = meiste Sprache). Einzelne "Ausreißer"-Fenster werden geglättet.
 4. Zusammenhängende Fenster derselben Gruppe -> Abschnitte; Wechsel zwischen
    Gruppen werden an die Mitte der nächsten echten Pause gelegt (Sprecherwechsel
    passieren fast immer in Pausen).
 5. Der Nutzer hört je Gruppe Beispiele und wählt die Zielgruppe(n). Alles
    andere sind "fremde" Abschnitte (mit kleinem Sicherheitsrand).

Dateien (alles im aktiven Lauf, data/current/speakers/):
    <Dateiname>.json   Analyse + Auswahl
    <Dateiname>.npz    Fensterzeiten, Fingerabdrücke, Gruppen
    <Dateiname>/gruppe<k>_<n>.wav   Hörbeispiele
    target.npy         gemittelter Fingerabdruck der zuletzt gewählten Zielstimme
                       (wird bei weiteren Dateien zur Vorauswahl genutzt)
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from modules import settings, pause_detect

SPEAKERS_DIR = config.CURRENT_RUN_DIR / "speakers"
MODEL_DIR = config.BASE_DIR / "models" / "spkrec-ecapa-voxceleb"
MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
SR = 16000
MAX_CLUSTERS = 6
EXAMPLES_PER_CLUSTER = 3
EXAMPLE_MAX_S = 6.0
# Fenster gilt als "Sprache", wenn mindestens so viel Anteil über der Pausenschwelle liegt
MIN_SPEECH_FRACTION = 0.6
# Ähnlichkeit (Kosinus) zur gemerkten Zielstimme, ab der eine Gruppe vorgewählt wird
PRESELECT_MIN_SIM = 0.55  # (Rückfall; seit 0.30.0 steuert die Einstellung SPEAKER_TARGET_MIN_SIM)
# Sicherheitsrand um fremde Abschnitte (s)
FOREIGN_MARGIN_S = 0.05
# Suche nach der leisesten Stelle um einen Sprecherwechsel (s)
CHANGE_SNAP_S = 1.0
# Mindestlänge einer Pause, auf die ein Sprecherwechsel einrastet (s)
SNAP_PAUSE_MIN_S = 0.15

_classifier = None


# ---------------------------------------------------------------------
# Modell
# ---------------------------------------------------------------------

def _device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _get_classifier():
    global _classifier
    if _classifier is not None:
        return _classifier
    from modules import torchaudio_compat
    torchaudio_compat.ensure_patched()
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:
        from speechbrain.pretrained import EncoderClassifier  # ältere speechbrain-Versionen
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"[speaker] lade Stimm-Modell {MODEL_SOURCE} (beim ersten Mal Download nach {MODEL_DIR}) ...", flush=True)
    _classifier = EncoderClassifier.from_hparams(
        source=MODEL_SOURCE, savedir=str(MODEL_DIR), run_opts={"device": _device()},
    )
    return _classifier


def release_model():
    global _classifier
    _classifier = None
    try:
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def embed_batch(waves: np.ndarray, batch_size: int = 32) -> np.ndarray:
    """waves: (N, T) float32 bei 16 kHz -> (N, D) L2-normiert."""
    import torch
    clf = _get_classifier()
    out = []
    with torch.no_grad():
        for i in range(0, len(waves), batch_size):
            x = torch.from_numpy(np.ascontiguousarray(waves[i:i + batch_size], dtype=np.float32)).to(_device())
            e = clf.encode_batch(x).squeeze(1)
            out.append(e.detach().cpu().numpy())
    emb = np.concatenate(out, axis=0) if out else np.zeros((0, 192), np.float32)
    return _l2(emb)


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-9)


# ---------------------------------------------------------------------
# Fenster
# ---------------------------------------------------------------------

def load_audio_16k(path: Path) -> np.ndarray:
    import librosa
    audio, sr = sf.read(str(path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    if sr != SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    return audio


def make_windows(audio: np.ndarray, win_s: float, hop_s: float):
    """Gibt (Startzeiten, Sprachanteil je Fenster) zurück. Fenster, die über das
    Ende hinausragen, entfallen, außer die Aufnahme ist kürzer als ein Fenster."""
    env_db, hop_t = pause_detect.envelope_db(audio, SR)
    thr = pause_detect.speech_threshold_db(env_db)
    speech = env_db >= thr
    total = len(audio) / SR
    starts = []
    t = 0.0
    while t + win_s <= total + 1e-6:
        starts.append(t)
        t += hop_s
    if not starts:
        starts = [0.0]
    frac = []
    for t0 in starts:
        i0, i1 = int(t0 / hop_t), max(int((t0 + win_s) / hop_t), int(t0 / hop_t) + 1)
        seg = speech[i0:i1]
        frac.append(float(seg.mean()) if len(seg) else 0.0)
    return np.array(starts), np.array(frac), env_db, hop_t, thr


# ---------------------------------------------------------------------
# Gruppieren
# ---------------------------------------------------------------------

def cluster_embeddings(emb: np.ndarray, dist_thr: float, max_clusters: int = MAX_CLUSTERS) -> np.ndarray:
    """Labels 0..K-1 (unsortiert). Kosinus-Abstand, mittlere Verknüpfung."""
    n = len(emb)
    if n == 0:
        return np.zeros(0, int)
    if n == 1:
        return np.zeros(1, int)
    from scipy.cluster.hierarchy import linkage, fcluster
    Z = linkage(emb, method="average", metric="cosine")
    lab = fcluster(Z, t=dist_thr, criterion="distance")
    if len(set(lab)) > max_clusters:
        lab = fcluster(Z, t=max_clusters, criterion="maxclust")
    _, lab = np.unique(lab, return_inverse=True)
    return lab.astype(int)


def sort_clusters_by_size(labels: np.ndarray, weights: np.ndarray):
    """Nummeriert die Gruppen nach Gesamtgewicht (Sprechdauer) absteigend um."""
    ks = sorted(set(labels.tolist()), key=lambda k: -float(weights[labels == k].sum()))
    remap = {k: i for i, k in enumerate(ks)}
    return np.array([remap[k] for k in labels], int)


def smooth_labels(labels: np.ndarray, size: int = 3) -> np.ndarray:
    """Mehrheitsfilter über benachbarte Fenster: ein einzelnes abweichendes
    Fenster zwischen zwei gleichen wird übernommen (Flackern vermeiden)."""
    if len(labels) < 3 or size < 3:
        return labels.copy()
    out = labels.copy()
    r = size // 2
    for i in range(len(labels)):
        lo, hi = max(0, i - r), min(len(labels), i + r + 1)
        vals, cnt = np.unique(labels[lo:hi], return_counts=True)
        out[i] = vals[int(np.argmax(cnt))]
    return out


def labels_to_segments(starts: np.ndarray, labels: np.ndarray, win_s: float, total_s: float):
    """Fenster -> Abschnitte (start, ende, gruppe). Die Grenze zwischen zwei
    Fenstern verschiedener Gruppen liegt mittig zwischen deren Zentren (übersprungene
    Pausenfenster erzeugen so keine Lücken)."""
    segs = []
    n = len(starts)
    if n == 0:
        return segs
    cur_k, cur_s = int(labels[0]), 0.0
    for i in range(1, n):
        if int(labels[i]) != cur_k:
            # Grenze mittig zwischen den Zentren der beiden Fenster
            b = (starts[i - 1] + starts[i]) / 2.0 + win_s / 2.0
            segs.append([cur_s, b, cur_k])
            cur_k, cur_s = int(labels[i]), b
    segs.append([cur_s, total_s, cur_k])
    return segs


def snap_changes(segs, env_db, hop_t, thr_db=None, radius_s=CHANGE_SNAP_S):
    """Verschiebt jede Grenze zwischen zwei Abschnitten verschiedener Gruppen in
    die Mitte einer ECHTEN PAUSE (>= SNAP_PAUSE_MIN_S unter der Sprachschwelle)
    im Umkreis; Sprecherwechsel liegen praktisch immer in Pausen. Bevorzugt wird
    die nächstgelegene, bei ähnlichem Abstand die längere Pause. Gibt es keine,
    Rückfall auf die leiseste Stelle (50 ms geglättet).

    Seit 0.27.1: Pausen statt nur leisester Stelle — im Praxistest lag die
    Grenze sonst in einer Lücke INNERHALB von "Washington" (Wortende abgeschnitten),
    obwohl 0,4 s später eine echte Pause lag."""
    out = [list(s) for s in segs]
    if thr_db is None:
        thr_db = pause_detect.speech_threshold_db(env_db)
    pauses = pause_detect.detect_pauses(env_db, hop_t, thr_db, SNAP_PAUSE_MIN_S)
    for i in range(len(out) - 1):
        b = out[i][1]
        best, best_score = None, None
        for ps, pe in pauses:
            if pe < b - radius_s or ps > b + radius_s:
                continue
            dist = 0.0 if ps <= b <= pe else min(abs(ps - b), abs(pe - b))
            score = dist - 0.5 * (pe - ps)
            if best_score is None or score < best_score:
                best, best_score = (ps, pe), score
        if best is not None:
            nb = (best[0] + best[1]) / 2.0
        else:
            i0 = max(0, int((b - radius_s) / hop_t))
            i1 = min(len(env_db) - 1, int((b + radius_s) / hop_t))
            if i1 <= i0:
                continue
            k = max(1, int(0.05 / hop_t))
            sm = np.convolve(env_db[i0:i1 + 1], np.ones(k) / k, mode="same")
            nb = (i0 + int(np.argmin(sm))) * hop_t
        lo = out[i][0] + 0.2
        hi = out[i + 1][1] - 0.2
        nb = min(max(nb, lo), max(lo, hi))
        out[i][1] = nb
        out[i + 1][0] = nb
    return out


def merge_adjacent(segs):
    out = []
    for s, e, k in segs:
        if out and out[-1][2] == k:
            out[-1][1] = e
        else:
            out.append([s, e, k])
    return out


# ---------------------------------------------------------------------
# Analyse einer Datei
# ---------------------------------------------------------------------

def target_min_sim() -> float:
    try:
        return float(settings.get("SPEAKER_TARGET_MIN_SIM"))
    except Exception:
        return PRESELECT_MIN_SIM


def _log_auto(name: str, res: dict):
    cl = res.get("clusters", [])
    sims = ", ".join(f"{c['id'] + 1}: {c['sim_to_target']:.2f}" if c.get("sim_to_target") is not None else f"{c['id'] + 1}: -"
                     for c in cl)
    fo = res.get("foreign", [])
    print(f"[speaker] AUTO {name}: Ähnlichkeit zur Zielstimme je Gruppe [{sims}] (Schwelle {target_min_sim():.2f}) -> "
          f"Zielgruppe(n) {[k + 1 for k in res.get('target', [])] or 'KEINE'}; "
          f"fremd: {len(fo)} Abschnitt(e), {sum(e - s for s, e in fo):.1f} s", flush=True)
    if res.get("window_sim_p5_p50"):
        p5, p50 = res["window_sim_p5_p50"]
        print(f"[speaker] AUTO {name}: Fenster-Prüfung: {res.get('refined_windows', 0)} Fenster der Zielgruppe(n) unter "
              f"{float(settings.get('SPEAKER_WINDOW_MIN_SIM')):.2f} als fremd gewertet (Ähnlichkeit der Zielfenster: "
              f"5%-Wert {p5:.2f}, Median {p50:.2f})", flush=True)
    if cl and not res.get("target"):
        best = max((c["sim_to_target"] for c in cl if c.get("sim_to_target") is not None), default=None)
        print(f"[speaker] WARNUNG {name}: keine Gruppe passt zur Zielstimme (beste Ähnlichkeit "
              f"{'-' if best is None else f'{best:.2f}'}) — die ganze Datei gilt als fremd und liefert keine Clips. "
              f"Ist die Zielstimme doch enthalten, SPEAKER_TARGET_MIN_SIM senken.", flush=True)


def _paths(stem: str):
    return SPEAKERS_DIR / f"{stem}.json", SPEAKERS_DIR / f"{stem}.npz", SPEAKERS_DIR / stem


def analyze_file(processed_path: Path, progress_cb=None, auto: bool = False) -> dict:
    """Analysiert eine Datei, schreibt json/npz/Beispiele und gibt das Ergebnis
    zurück (siehe load_analysis). auto=True (seit 0.30.0): Zielgruppen werden
    OHNE Nutzerbestätigung allein anhand der Ähnlichkeit zur gemerkten Zielstimme
    gewählt (alle anderen Stimmen gelten als fremd); braucht target.npy."""
    win_s = float(settings.get("SPEAKER_WINDOW_S"))
    hop_s = float(settings.get("SPEAKER_HOP_S"))
    dist = float(settings.get("SPEAKER_CLUSTER_DIST"))
    stem = processed_path.stem
    SPEAKERS_DIR.mkdir(parents=True, exist_ok=True)
    if auto and load_target_centroid() is None:
        raise ValueError("Keine gemerkte Zielstimme (target.npy) — erst bei einer Datei die Zielstimme wählen "
                         "und „Auswahl übernehmen“ klicken.")

    audio = load_audio_16k(processed_path)
    total = len(audio) / SR
    starts, frac, env_db, hop_t, thr = make_windows(audio, win_s, hop_s)
    keep = np.where(frac >= MIN_SPEECH_FRACTION)[0]
    print(f"[speaker] {processed_path.name}: {total:.1f} s, {len(starts)} Fenster à {win_s} s, "
          f"{len(keep)} mit Sprache", flush=True)
    if len(keep) < 2:
        result = {"file": processed_path.name, "duration_s": total, "clusters": [], "segments": [],
                  "window_s": win_s, "hop_s": hop_s, "target": [], "foreign": [],
                  "confirmed": bool(auto), "auto": bool(auto)}
        _save(stem, result, None)
        return result

    wlen = int(win_s * SR)
    waves = np.zeros((len(keep), wlen), np.float32)
    for j, idx in enumerate(keep):
        i0 = int(starts[idx] * SR)
        chunk = audio[i0:i0 + wlen]
        waves[j, :len(chunk)] = chunk
    emb_parts = []
    bs = 32
    for i in range(0, len(waves), bs):
        emb_parts.append(embed_batch(waves[i:i + bs], batch_size=bs))
        if progress_cb:
            progress_cb(min(i + bs, len(waves)), len(waves))
    emb = np.concatenate(emb_parts, axis=0)

    labels = cluster_embeddings(emb, dist)
    labels = sort_clusters_by_size(labels, np.ones(len(labels)))
    labels = smooth_labels(labels, 3)
    labels = sort_clusters_by_size(labels, np.ones(len(labels)))

    kept_starts = starts[keep]
    segs = labels_to_segments(kept_starts, labels, win_s, total)
    # Wechsel an die leiseste Stelle legen, dann benachbarte gleiche verschmelzen
    segs = snap_changes(segs, env_db, hop_t, thr)
    segs = merge_adjacent(segs)

    k_count = int(labels.max()) + 1
    centroids = np.stack([_l2(emb[labels == k].mean(axis=0, keepdims=True))[0] for k in range(k_count)])
    # Gesamtdauer je Gruppe aus den Abschnitten (nur Sprachanteil zählt nicht extra)
    dur = [0.0] * k_count
    for s, e, k in segs:
        dur[k] += e - s
    ref = load_target_centroid()
    clusters = []
    for k in range(k_count):
        sim = float(centroids[k] @ ref) if ref is not None else None
        clusters.append({"id": k, "duration_s": round(dur[k], 2), "sim_to_target": None if sim is None else round(sim, 3)})

    examples = _write_examples(stem, audio, segs, k_count)
    for c in clusters:
        c["examples"] = examples.get(c["id"], [])

    min_sim = target_min_sim()
    if ref is not None:
        target = [c["id"] for c in clusters if c["sim_to_target"] is not None and c["sim_to_target"] >= min_sim]
    else:
        target = []
    if not target and clusters and not auto:
        target = [0]

    result = {
        "file": processed_path.name, "duration_s": round(total, 2), "window_s": win_s, "hop_s": hop_s,
        "cluster_dist": dist,
        "clusters": clusters,
        "segments": [[round(s, 3), round(e, 3), int(k)] for s, e, k in segs],
        "target": target, "foreign": [], "confirmed": bool(auto), "auto": bool(auto),
    }
    result["foreign"] = compute_foreign(result["segments"], target)
    _save(stem, result, {"starts": kept_starts, "labels": labels, "emb": emb, "centroids": centroids})
    print(f"[speaker] {processed_path.name}: {k_count} Stimm-Gruppe(n): "
          + ", ".join(f"{c['id'] + 1}: {c['duration_s']:.0f} s" for c in clusters), flush=True)
    if auto:
        result = refine_target_windows(processed_path, result)
        _log_auto(processed_path.name, result)
    return result


def _write_examples(stem: str, audio: np.ndarray, segs, k_count: int) -> dict:
    """Je Gruppe bis zu EXAMPLES_PER_CLUSTER Hörbeispiele aus den längsten Abschnitten."""
    _, _, ex_dir = _paths(stem)
    if ex_dir.exists():
        for f in ex_dir.glob("*.wav"):
            f.unlink()
    ex_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for k in range(k_count):
        mine = sorted([s for s in segs if s[2] == k], key=lambda s: -(s[1] - s[0]))
        files = []
        for n, (s, e, _k) in enumerate(mine[:EXAMPLES_PER_CLUSTER]):
            length = min(e - s, EXAMPLE_MAX_S)
            c0 = s + ((e - s) - length) / 2.0
            i0, i1 = int(c0 * SR), int((c0 + length) * SR)
            if i1 - i0 < int(0.5 * SR):
                continue
            p = ex_dir / f"gruppe{k + 1}_{n + 1}.wav"
            sf.write(str(p), audio[i0:i1], SR, subtype="PCM_16")
            files.append(str(p))
        out[k] = files
    return out


def compute_foreign(segments, target, margin_s: float = FOREIGN_MARGIN_S):
    """Abschnitte aller NICHT gewählten Gruppen, mit Sicherheitsrand erweitert,
    überlappende verschmolzen."""
    tset = set(int(t) for t in target)
    out = []
    for s, e, k in segments:
        if int(k) in tset:
            continue
        s2, e2 = max(0.0, s - margin_s), e + margin_s
        if out and s2 <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e2)
        else:
            out.append([round(s2, 3), round(e2, 3)])
    return out


def _save(stem: str, result: dict, arrays):
    jp, np_path, _ = _paths(stem)
    SPEAKERS_DIR.mkdir(parents=True, exist_ok=True)
    with open(jp, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    if arrays is not None:
        np.savez_compressed(np_path, **arrays)


def load_analysis(stem: str):
    jp, _, _ = _paths(stem)
    if not jp.exists():
        return None
    try:
        with open(jp, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def apply_selection(stem: str, target: list) -> dict:
    """Speichert die gewählten Zielgruppen, berechnet die fremden Abschnitte und
    merkt sich den Fingerabdruck der Zielstimme für weitere Dateien."""
    res = load_analysis(stem)
    if res is None:
        raise FileNotFoundError(f"Keine Sprecher-Analyse für {stem}")
    target = sorted(set(int(t) for t in target))
    res["target"] = target
    res["foreign"] = compute_foreign(res["segments"], target)
    res["confirmed"] = True
    jp, np_path, _ = _paths(stem)
    with open(jp, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    if target and np_path.exists():
        save_self_centroid(stem, target)
        data = np.load(np_path)
        cent = data["centroids"]
        sel = [t for t in target if t < len(cent)]
        if sel:
            vec = _l2(np.mean(cent[sel], axis=0, keepdims=True))[0]
            np.save(SPEAKERS_DIR / "target.npy", vec)
    return res


def load_target_centroid():
    p = SPEAKERS_DIR / "target.npy"
    if not p.exists():
        return None
    try:
        return np.load(p)
    except Exception:
        return None


def _self_path(stem: str) -> Path:
    return SPEAKERS_DIR / f"{stem}_target.npy"


def load_self_centroid(stem: str):
    """Eigener Zielstimmen-Fingerabdruck einer Datei (seit 0.33.0), None wenn nicht vorhanden."""
    p = _self_path(stem)
    if not p.exists():
        return None
    try:
        return np.load(p)
    except Exception:
        return None


def save_self_centroid(stem: str, target) -> "np.ndarray | None":
    """Fingerabdruck der Zielstimme aus den Fenstern der gewählten Zielgruppe SELBST (seit 0.33.0).
    Besser als ein kurzer Referenz-Clip: viele Minuten Material derselben Aufnahme. Ausreißer-Fenster
    (fremde Stimmen, die in die Gruppe gerutscht sind) werden in drei Runden aussortiert
    (jeweils die 25 % am wenigsten ähnlichen Fenster)."""
    _, np_path, _ = _paths(stem)
    if not target or not np_path.exists():
        return None
    data = np.load(np_path)
    emb, labels = data["emb"], data["labels"]
    sel = emb[np.isin(labels, list(target))]
    if len(sel) == 0:
        return None
    vec = _l2(sel.mean(axis=0, keepdims=True))[0]
    for _ in range(3):
        if len(sel) < 8:
            break
        sims = sel @ vec
        keep = sims >= np.percentile(sims, 25)
        if keep.sum() < 4:
            break
        sel = sel[keep]
        vec = _l2(sel.mean(axis=0, keepdims=True))[0]
    SPEAKERS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(_self_path(stem), vec)
    return vec


def refine_target_windows(processed_path: Path, res: dict) -> dict:
    """Prüfung PRO FENSTER (seit 0.30.1): Eine Gruppe aus mehreren Stimmen hat
    einen verwässerten Mittelwert (Praxistest 0.30.0: Zielgruppe mit Ähnlichkeit
    0.66/0.73 statt ~0.9, dort steckten fremde Stimmen drin). Fenster der Zielgruppen,
    deren (über 5 Fenster geglättete) Ähnlichkeit zur Zielstimme unter
    SPEAKER_WINDOW_MIN_SIM liegt, werden zusätzlich als fremd gewertet. 0 = aus.
    Rechnet immer von den gespeicherten Originalgruppen (idempotent)."""
    try:
        min_sim = float(settings.get("SPEAKER_WINDOW_MIN_SIM"))
    except Exception:
        min_sim = 0.0
    ref = load_target_centroid()
    stem = processed_path.stem
    _, np_path, _ = _paths(stem)
    own = save_self_centroid(stem, res.get("target") or [])
    if own is not None and int(settings.get("SPEAKER_WINDOW_SELF")) == 1:
        ref = own     # seit 0.33.0: Vergleich mit dem Fingerabdruck der gewählten Gruppe selbst statt mit dem (oft kurzen) Referenz-Clip
    if min_sim <= 0 or ref is None or not res.get("target") or not np_path.exists():
        return res
    from scipy.ndimage import median_filter
    data = np.load(np_path)
    starts, labels, emb = data["starts"], data["labels"], data["emb"]
    if len(labels) < 5:
        return res
    sims = emb @ ref
    sm = median_filter(sims, size=5, mode="nearest")
    tmask = np.isin(labels, res["target"])
    bad = tmask & (sm < min_sim)
    win_s = float(res.get("window_s", settings.get("SPEAKER_WINDOW_S")))
    hop_s = float(res.get("hop_s", settings.get("SPEAKER_HOP_S")))
    if tmask.any():
        q = np.percentile(sims[tmask], [5, 50])
        res["window_sim_p5_p50"] = [round(float(q[0]), 3), round(float(q[1]), 3)]
    res["refined_windows"] = int(bad.sum())
    new_labels = labels.copy()
    new_labels[bad] = int(len(res["clusters"]))   # zusätzliche "Rest"-Gruppe (nur intern)
    audio = load_audio_16k(processed_path)
    total = len(audio) / SR
    _st, _frac, env_db, hop_t, thr = make_windows(audio, win_s, hop_s)
    segs = labels_to_segments(starts, new_labels, win_s, total)
    segs = merge_adjacent(snap_changes(segs, env_db, hop_t, thr))
    res["segments"] = [[round(a, 3), round(b, 3), int(k)] for a, b, k in segs]
    res["foreign"] = compute_foreign(res["segments"], res["target"])
    jp, _, _ = _paths(stem)
    with open(jp, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    return res


def auto_select_file(processed_path: Path, progress_cb=None) -> dict:
    """Wählt für eine Datei die Zielgruppen automatisch (Ähnlichkeit zur gemerkten
    Zielstimme >= SPEAKER_TARGET_MIN_SIM) und bestätigt sie. Eine bereits
    vorhandene Analyse wird wiederverwendet (nur die Auswahl wird neu berechnet,
    ohne neues Einbetten); sonst wird die Datei analysiert."""
    ref = load_target_centroid()
    if ref is None:
        raise ValueError("Keine gemerkte Zielstimme (target.npy).")
    stem = processed_path.stem
    res = load_analysis(stem)
    jp, np_path, _ = _paths(stem)
    if res and res.get("clusters") and np_path.exists():
        cent = np.load(np_path)["centroids"]
        min_sim = target_min_sim()
        for c in res["clusters"]:
            if c["id"] < len(cent):
                c["sim_to_target"] = round(float(cent[c["id"]] @ ref), 3)
        res["target"] = [c["id"] for c in res["clusters"]
                         if c.get("sim_to_target") is not None and c["sim_to_target"] >= min_sim]
        res["foreign"] = compute_foreign(res["segments"], res["target"])
        res["confirmed"], res["auto"] = True, True
        with open(jp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=2)
        res = refine_target_windows(processed_path, res)
        _log_auto(processed_path.name, res)
        return res
    return analyze_file(processed_path, progress_cb=progress_cb, auto=True)


def _speaker_foreign_for_file(processed_name: str) -> list:
    """Fremde Intervalle [(s, e), ...] einer Datei (Tab 3 und Export). Bestätigte
    Auswahl (manuell ODER automatisch) wird verwendet. Ist noch nichts bestätigt,
    aber eine Zielstimme gemerkt und SPEAKER_AUTO_APPLY = 1, wird die Auswahl
    automatisch getroffen (seit 0.30.0: alle Stimmen außer der Zielstimme raus).
    Sonst bleibt das Verhalten unverändert (keine Entfernung)."""
    res = load_analysis(Path(processed_name).stem)
    if res and res.get("confirmed"):
        return [(float(s), float(e)) for s, e in res.get("foreign", [])]
    try:
        if int(settings.get("SPEAKER_AUTO_APPLY")) == 1 and load_target_centroid() is not None:
            path = Path(config.PROCESSED_DIR) / processed_name
            if path.exists():
                try:
                    res = auto_select_file(path)
                finally:
                    release_model()
                return [(float(s), float(e)) for s, e in res.get("foreign", [])]
    except Exception as e:
        print(f"[speaker] Automatische Sprecher-Auswahl für {processed_name} fehlgeschlagen "
              f"({type(e).__name__}: {e}) — Datei bleibt unverändert.", flush=True)
    return []


def foreign_for_file(processed_name: str) -> list:
    """Auszulassende Intervalle einer Datei für Tab 3 und Export: fremde Sprecher (Tab 2b).
    (Musik wird seit 0.31.3 NICHT mehr als Intervall behandelt, sondern je Clip markiert:
    modules/music_detect.py.)"""
    return _speaker_foreign_for_file(processed_name)


def summarize(res: dict) -> str:
    if not res:
        return "-"
    fo = res.get("foreign", [])
    tot = sum(e - s for s, e in fo)
    return (f"{len(res.get('clusters', []))} Gruppe(n); Zielstimme: "
            + (", ".join(str(t + 1) for t in res.get("target", [])) or "-")
            + f"; fremde Abschnitte: {len(fo)} ({tot:.1f} s)")
