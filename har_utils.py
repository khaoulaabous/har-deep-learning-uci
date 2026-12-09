# -*- coding: utf-8 -*-
"""
har_utils.py - Fonctions partagées par le notebook et l'application Streamlit
==============================================================================

Projet : Reconnaissance des activités humaines (UCI HAR) - Deep Learning.

Ce module est volontairement indépendant de TensorFlow : il ne contient que
NumPy / Pandas. Il est utilisé à l'identique :

  * dans le notebook (chargement, normalisation, reconstruction de fenêtres) ;
  * dans l'application Streamlit (lecture du fichier utilisateur, validation,
    prétraitement).

Utiliser le MÊME code des deux côtés garantit que le prétraitement appliqué
en production est strictement identique à celui de l'entraînement.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Constantes du problème
# --------------------------------------------------------------------------
# Ordre des canaux : il est FIGÉ. Le modèle entraîné attend exactement cet ordre.
SIGNAL_NAMES: List[str] = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
N_CHANNELS: int = len(SIGNAL_NAMES)          # 9
WINDOW_LENGTH: int = 128                     # 128 échantillons = 2,56 s
SAMPLING_RATE_HZ: int = 50                   # fréquence d'échantillonnage UCI HAR
DEFAULT_CLASS_NAMES: List[str] = [
    "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
    "SITTING", "STANDING", "LAYING",
]
MAX_WINDOWS: int = 300                       # limite de l'application web


class InputFormatError(ValueError):
    """Erreur de format du fichier fourni (message destiné à l'utilisateur)."""


# --------------------------------------------------------------------------
# 1. Chargement du dataset UCI HAR
# --------------------------------------------------------------------------
def load_activity_labels(dataset_dir) -> List[str]:
    """Lit activity_labels.txt et renvoie les noms ordonnés (id 1..6 -> index 0..5)."""
    path = Path(dataset_dir) / "activity_labels.txt"
    if not path.is_file():
        return list(DEFAULT_CLASS_NAMES)
    df = pd.read_csv(path, sep=r"\s+", header=None, names=["id", "name"])
    df = df.sort_values("id")
    if list(df["id"]) != [1, 2, 3, 4, 5, 6]:
        raise ValueError(f"activity_labels.txt inattendu : {df.to_dict('list')}")
    return [str(n) for n in df["name"]]


def load_split(dataset_dir, split: str, signal_names: Sequence[str] = SIGNAL_NAMES,
               verbose: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Charge une partition officielle ('train' ou 'test').

    Retourne
    --------
    X : (N, 128, 9) float32  - fenêtres x échantillons temporels x canaux
    y : (N,) int64           - classes 0..5 (UCI : 1..6, décalées de -1)
    subjects : (N,) int64    - identifiant du volontaire pour chaque fenêtre
    """
    if split not in ("train", "test"):
        raise ValueError("split doit valoir 'train' ou 'test'.")
    split_dir = Path(dataset_dir) / split
    inertial_dir = split_dir / "Inertial Signals"
    if not inertial_dir.is_dir():
        raise FileNotFoundError(
            f"Dossier introuvable : {inertial_dir}\n"
            "Vérifiez DATASET_DIR (attention au dossier 'UCI HAR Dataset' parfois imbriqué deux fois)."
        )

    channels, n_rows = [], None
    for name in signal_names:
        fpath = inertial_dir / f"{name}_{split}.txt"
        if not fpath.is_file():
            raise FileNotFoundError(f"Fichier manquant : {fpath}")
        arr = pd.read_csv(fpath, sep=r"\s+", header=None).to_numpy(dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != WINDOW_LENGTH:
            raise ValueError(f"{fpath.name} : forme {arr.shape}, attendu (N, {WINDOW_LENGTH}).")
        if n_rows is None:
            n_rows = arr.shape[0]
        elif arr.shape[0] != n_rows:
            raise ValueError(f"{fpath.name} : {arr.shape[0]} lignes, les autres fichiers en ont {n_rows}.")
        channels.append(arr)
        if verbose:
            print(f"  [{split}] {fpath.name:<24s} -> {arr.shape}")

    X = np.stack(channels, axis=-1).astype(np.float32)       # (N, 128, 9)

    y_raw = np.loadtxt(split_dir / f"y_{split}.txt", dtype=np.int64, ndmin=1)
    subjects = np.loadtxt(split_dir / f"subject_{split}.txt", dtype=np.int64, ndmin=1)
    if not (len(y_raw) == len(subjects) == X.shape[0]):
        raise ValueError(
            f"Incohérence : X={X.shape[0]} fenêtres, y={len(y_raw)}, subjects={len(subjects)}."
        )
    if y_raw.min() < 1 or y_raw.max() > 6:
        raise ValueError(f"Labels hors de [1, 6] : min={y_raw.min()}, max={y_raw.max()}.")
    return X, y_raw - 1, subjects


def load_split_cached(dataset_dir, split: str, cache_dir=None, force_reload: bool = False,
                      verbose: bool = True):
    """Comme load_split, mais met le tenseur en cache (.npz) pour éviter de relire Drive."""
    cache_path = Path(cache_dir) / f"har_{split}_tensors.npz" if cache_dir else None
    if cache_path is not None and cache_path.is_file() and not force_reload:
        d = np.load(cache_path)
        X, y, s = d["X"], d["y"], d["subjects"]
        if X.ndim == 3 and X.shape[1:] == (WINDOW_LENGTH, N_CHANNELS):
            if verbose:
                print(f"  [{split}] chargé depuis le cache : {cache_path.name} -> {X.shape}")
            return X, y, s
    X, y, s = load_split(dataset_dir, split, verbose=verbose)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, X=X, y=y, subjects=s)
        if verbose:
            print(f"  [{split}] cache écrit : {cache_path}")
    return X, y, s


# --------------------------------------------------------------------------
# 2. Normalisation (ajustée sur le seul ensemble d'entraînement)
# --------------------------------------------------------------------------
class ChannelStandardScaler:
    """
    Standardisation z-score PAR CANAL : x' = (x - mu_c) / sigma_c.

    mu_c et sigma_c sont calculés sur toutes les fenêtres ET tous les instants
    temporels d'un canal c (axes 0 et 1 du tenseur (N, T, C)), sur
    l'ensemble d'entraînement uniquement. On conserve ainsi la forme du signal
    (contrairement à une normalisation fenêtre par fenêtre) et on partage la
    même transformation entre train, validation, test et application web.
    """

    def __init__(self, eps: float = 1e-8):
        self.eps = eps
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "ChannelStandardScaler":
        if X.ndim != 3:
            raise ValueError(f"X doit avoir 3 dimensions (N, T, C), reçu {X.shape}.")
        self.mean_ = X.mean(axis=(0, 1), dtype=np.float64)
        std = X.std(axis=(0, 1), dtype=np.float64)
        self.std_ = np.where(std < self.eps, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Le scaler n'est pas ajusté (appelez fit ou load).")
        if X.ndim != 3 or X.shape[-1] != len(self.mean_):
            raise ValueError(
                f"Forme inattendue {X.shape} : attendu (N, T, {len(self.mean_)}) pour ce scaler."
            )
        return ((X - self.mean_) / self.std_).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    # ---- sauvegarde / chargement -----------------------------------------
    def to_dict(self) -> Dict:
        return {
            "type": "ChannelStandardScaler",
            "signal_names": SIGNAL_NAMES,
            "mean": [float(v) for v in self.mean_],
            "std": [float(v) for v in self.std_],
            "eps": self.eps,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "ChannelStandardScaler":
        sc = cls(eps=float(d.get("eps", 1e-8)))
        sc.mean_ = np.asarray(d["mean"], dtype=np.float64)
        sc.std_ = np.asarray(d["std"], dtype=np.float64)
        if len(sc.mean_) != len(sc.std_):
            raise ValueError("mean et std de longueurs différentes.")
        return sc

    def save(self, json_path, pkl_path=None) -> None:
        """JSON (lisible, indépendant des versions) + .pkl optionnel (joblib, simple dict)."""
        Path(json_path).parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        if pkl_path is not None:
            import joblib
            joblib.dump(self.to_dict(), pkl_path)

    @classmethod
    def load(cls, json_path=None, pkl_path=None) -> "ChannelStandardScaler":
        if json_path is not None and Path(json_path).is_file():
            with open(json_path, "r", encoding="utf-8") as f:
                return cls.from_dict(json.load(f))
        if pkl_path is not None and Path(pkl_path).is_file():
            import joblib
            return cls.from_dict(joblib.load(pkl_path))
        raise FileNotFoundError("Aucun fichier de scaler trouvé (scaler.json / scaler.pkl).")


# --------------------------------------------------------------------------
# 3. Reconstruction de signaux continus à partir des fenêtres chevauchantes
# --------------------------------------------------------------------------
# Le dataset UCI HAR est annoncé avec des fenêtres de 128 échantillons et un
# chevauchement de 50 % : la 2e moitié de la fenêtre i devrait être égale à la
# 1re moitié de la fenêtre i+1. On VÉRIFIE cette propriété (elle n'est pas
# supposée vraie) puis on chaîne les fenêtres pour obtenir des segments continus.
def _half_key(block: np.ndarray, decimals: int) -> bytes:
    # "+ 0.0" transforme -0.0 en 0.0 pour que les clés d'égalité soient identiques
    return (np.round(block, decimals) + 0.0).astype(np.float32).tobytes()


def find_overlap_successors(X: np.ndarray, y: np.ndarray, subjects: np.ndarray,
                            channels: Optional[Sequence[int]] = None,
                            decimals: int = 5) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Pour chaque fenêtre i, cherche la fenêtre j dont la 1re moitié coïncide avec la
    2e moitié de i (même sujet, même activité). Méthode indépendante de l'ordre des
    lignes (table de hachage), donc robuste si le fichier est mélangé.

    Retourne (successor, predecessor, stats) ; -1 = pas de lien.
    """
    n, T, _ = X.shape
    if T % 2 != 0:
        raise ValueError("La longueur de fenêtre doit être paire pour un chevauchement de 50 %.")
    step = T // 2
    ch = list(range(X.shape[2])) if channels is None else list(channels)

    first_half: Dict[bytes, List[int]] = {}
    for i in range(n):
        first_half.setdefault(_half_key(X[i, :step][:, ch], decimals), []).append(i)

    succ = np.full(n, -1, dtype=np.int64)
    n_ambiguous = 0
    for i in range(n):
        cands = [j for j in first_half.get(_half_key(X[i, step:][:, ch], decimals), [])
                 if j != i and subjects[j] == subjects[i] and y[j] == y[i]]
        if len(cands) == 1:
            succ[i] = cands[0]
        elif len(cands) > 1:
            n_ambiguous += 1
            if (i + 1) in cands:
                succ[i] = i + 1

    pred = np.full(n, -1, dtype=np.int64)
    for i in range(n):                      # un prédécesseur unique par fenêtre
        j = succ[i]
        if j >= 0:
            if pred[j] == -1:
                pred[j] = i
            else:
                succ[i] = -1

    linked = succ >= 0
    stats = {
        "n_windows": int(n),
        "n_links": int(linked.sum()),
        "link_rate": float(linked.mean()) if n else 0.0,
        "adjacent_rate": float((succ == np.arange(n) + 1).mean()) if n else 0.0,
        "n_ambiguous": int(n_ambiguous),
        "channels_used": ch,
    }
    return succ, pred, stats


def overlap_max_abs_diff(X: np.ndarray, succ: np.ndarray) -> np.ndarray:
    """Écart absolu maximal (par canal) entre 2e moitié de i et 1re moitié de succ[i]."""
    idx = np.where(succ >= 0)[0]
    if len(idx) == 0:
        return np.full(X.shape[2], np.nan)
    step = X.shape[1] // 2
    diff = np.abs(X[idx, step:, :] - X[succ[idx], :step, :])
    return diff.max(axis=(0, 1))


def build_segments(X: np.ndarray, y: np.ndarray, subjects: np.ndarray,
                   succ: np.ndarray, pred: np.ndarray) -> List[Dict]:
    """
    Chaîne les fenêtres liées en segments continus.
    Un segment de L fenêtres de 128 contient 64 * (L + 1) échantillons.
    """
    n, T, _ = X.shape
    step = T // 2
    visited = np.zeros(n, dtype=bool)
    segments: List[Dict] = []

    def _make(chain: List[int]) -> Dict:
        parts = [X[chain[0]]] + [X[k, step:, :] for k in chain[1:]]
        return {"signal": np.concatenate(parts, axis=0), "label": int(y[chain[0]]),
                "subject": int(subjects[chain[0]]), "windows": chain}

    for start in np.where(pred == -1)[0]:
        chain = [int(start)]
        visited[start] = True
        while succ[chain[-1]] >= 0 and not visited[succ[chain[-1]]]:
            nxt = int(succ[chain[-1]])
            chain.append(nxt)
            visited[nxt] = True
        segments.append(_make(chain))
    for i in np.where(~visited)[0]:         # sécurité : cycles éventuels
        segments.append(_make([int(i)]))
    return segments


def segments_to_windows(segments: List[Dict], window_length: int,
                        stride: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Redécoupe les segments continus en fenêtres de longueur donnée (stride = 50 % par défaut).
    Chaque fenêtre hérite du label et du sujet de son segment (un segment = 1 activité, 1 sujet).
    Les segments trop courts pour contenir une fenêtre sont ignorés.
    """
    stride = stride or max(1, window_length // 2)
    xs, ys, ss = [], [], []
    for seg in segments:
        sig = seg["signal"]
        for s in range(0, len(sig) - window_length + 1, stride):
            xs.append(sig[s:s + window_length])
            ys.append(seg["label"])
            ss.append(seg["subject"])
    if not xs:
        raise ValueError(f"Aucune fenêtre de longueur {window_length} n'a pu être construite.")
    return (np.stack(xs).astype(np.float32), np.asarray(ys, dtype=np.int64),
            np.asarray(ss, dtype=np.int64))


# --------------------------------------------------------------------------
# 4. Lecture et validation d'un fichier utilisateur (application Streamlit)
# --------------------------------------------------------------------------
FORMAT_DOC_MD = f"""
### Format de fichier accepté

Le modèle a été entraîné sur des **fenêtres de {WINDOW_LENGTH} échantillons**
({WINDOW_LENGTH / SAMPLING_RATE_HZ:.2f} s à {SAMPLING_RATE_HZ} Hz) décrites par **{N_CHANNELS} signaux**.
Un fichier qui ne respecte pas ce format est **rejeté** (le modèle ne peut pas prédire à partir d'un fichier arbitraire).

**Option 1 - fichier texte `.csv` / `.txt` (recommandé)**

* Une **ligne = un instant** (échantillon à {SAMPLING_RATE_HZ} Hz), avec une **ligne d'en-tête**.
* Neuf colonnes nommées exactement (ordre libre, casse ignorée) :
  `{"`, `".join(SIGNAL_NAMES)}`.
* Une **fenêtre = {WINDOW_LENGTH} lignes consécutives**. Un fichier de N fenêtres contient donc
  {WINDOW_LENGTH} x N lignes, dans l'ordre chronologique.
  Alternative : ajouter une colonne `window_id` ; chaque identifiant doit alors avoir exactement {WINDOW_LENGTH} lignes.
* Séparateur détecté automatiquement (`,` `;` tabulation ou espace) ; point comme séparateur décimal.
* Colonnes supplémentaires (ex. `time`) ignorées. Maximum : {MAX_WINDOWS} fenêtres.

**Option 2 - fichier NumPy `.npy`** : tableau numérique de forme `({WINDOW_LENGTH}, {N_CHANNELS})`
(une fenêtre) ou `(N, {WINDOW_LENGTH}, {N_CHANNELS})` (N fenêtres), canaux dans l'ordre ci-dessus.

**Unités (identiques à UCI HAR)** : accélérations en **g** (1 g = 9,81 m/s²), gyroscope en **rad/s**.
`total_acc` = accéléromètre complet (gravité incluse) ; `body_acc` = accélération du corps, **gravité retirée**
(filtre passe-bas de Butterworth, fréquence de coupure 0,3 Hz dans UCI HAR).

**Ne normalisez pas vos données** : l'application applique elle-même la normalisation apprise sur l'entraînement.
"""


@dataclass
class PreparedInput:
    """Résultat de la validation : tenseur prêt à normaliser + informations d'audit."""
    X: np.ndarray                                   # (n_windows, 128, 9) float32 BRUT (non normalisé)
    window_ids: List[str]
    warnings: List[str] = field(default_factory=list)
    info: Dict = field(default_factory=dict)


def _decode_text(raw: bytes) -> str:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise InputFormatError("Impossible de décoder le fichier texte (encodage non reconnu).")


def _check_values(X: np.ndarray) -> List[str]:
    """Contrôles de plausibilité physique (avertissements, pas des erreurs)."""
    warns: List[str] = []
    names = {n: i for i, n in enumerate(SIGNAL_NAMES)}
    tot = X[:, :, [names["total_acc_x"], names["total_acc_y"], names["total_acc_z"]]]
    norm_med = float(np.median(np.linalg.norm(tot, axis=-1)))
    if 8.0 <= norm_med <= 11.0:
        warns.append(
            f"La norme médiane de total_acc vaut {norm_med:.2f} : vos accélérations semblent être en m/s². "
            "Le modèle attend des g : divisez par 9,80665."
        )
    elif norm_med < 0.5 or norm_med > 1.6:
        warns.append(
            f"La norme médiane de total_acc vaut {norm_med:.2f} g, alors que ~1 g est attendu au repos "
            "(gravité). Vérifiez les unités et l'ordre des colonnes."
        )
    body = X[:, :, [names["body_acc_x"], names["body_acc_y"], names["body_acc_z"]]]
    if float(np.abs(body).max()) > 5.0:
        warns.append("body_acc contient des valeurs > 5 g : vérifiez les unités et que la gravité a bien été retirée.")
    gyro = X[:, :, [names["body_gyro_x"], names["body_gyro_y"], names["body_gyro_z"]]]
    if float(np.abs(gyro).max()) > 20.0:
        warns.append("body_gyro contient des valeurs > 20 rad/s : le gyroscope est peut-être en degrés/s (convertissez en rad/s).")
    if float(X.std()) == 0.0:
        warns.append("Tous les signaux sont constants : la prédiction n'aurait pas de sens.")
    return warns


def prepare_input(raw: bytes, filename: str, max_windows: int = MAX_WINDOWS) -> PreparedInput:
    """
    Lit un fichier (.csv/.txt/.npy), vérifie sa structure et renvoie les fenêtres brutes
    (n, 128, 9). Lève InputFormatError avec un message clair en cas de problème.
    """
    ext = Path(filename).suffix.lower()
    if not raw:
        raise InputFormatError("Le fichier est vide.")

    # ---------------- Cas .npy ----------------
    if ext == ".npy":
        try:
            arr = np.load(io.BytesIO(raw), allow_pickle=False)
        except Exception as exc:
            raise InputFormatError(f"Fichier .npy illisible ({exc}).") from exc
        if not np.issubdtype(arr.dtype, np.number):
            raise InputFormatError(f"Le tableau .npy doit être numérique (dtype reçu : {arr.dtype}).")
        if arr.ndim == 2:
            arr = arr[None, ...]
        if arr.ndim != 3:
            raise InputFormatError(
                f"Forme {arr.shape} invalide : attendu ({WINDOW_LENGTH}, {N_CHANNELS}) ou (N, {WINDOW_LENGTH}, {N_CHANNELS})."
            )
        if arr.shape[1:] == (N_CHANNELS, WINDOW_LENGTH):
            raise InputFormatError(
                f"Axes inversés : forme {arr.shape}. Transposez avec arr.transpose(0, 2, 1) pour obtenir (N, {WINDOW_LENGTH}, {N_CHANNELS})."
            )
        if arr.shape[1:] != (WINDOW_LENGTH, N_CHANNELS):
            raise InputFormatError(
                f"Forme {arr.shape} invalide : chaque fenêtre doit être ({WINDOW_LENGTH}, {N_CHANNELS}) "
                f"({WINDOW_LENGTH} instants x {N_CHANNELS} canaux)."
            )
        X = arr.astype(np.float64)
        ids = [str(i + 1) for i in range(X.shape[0])]
        extra: List[str] = []

    # ---------------- Cas texte ----------------
    elif ext in (".csv", ".txt", ".tsv"):
        text = _decode_text(raw)
        try:
            df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
        except Exception as exc:
            raise InputFormatError(f"Impossible de lire le tableau ({exc}). Vérifiez le séparateur et l'en-tête.") from exc
        if df.shape[0] == 0 or df.shape[1] == 0:
            raise InputFormatError("Le fichier ne contient aucune donnée.")
        df.columns = [str(c).strip().lower() for c in df.columns]

        missing = [c for c in SIGNAL_NAMES if c not in df.columns]
        if missing:
            raise InputFormatError(
                "Colonnes manquantes : " + ", ".join(missing) + ".\n"
                f"Colonnes trouvées : {', '.join(df.columns[:15])}{' ...' if len(df.columns) > 15 else ''}.\n"
                "Rappel : une ligne d'en-tête avec les 9 noms exacts est obligatoire."
            )
        extra = [c for c in df.columns if c not in SIGNAL_NAMES and c != "window_id"]

        sig = df[SIGNAL_NAMES].apply(pd.to_numeric, errors="coerce")
        bad = sig.isna()
        if bad.values.any():
            r, c = np.argwhere(bad.values)[0]
            raise InputFormatError(
                f"{int(bad.values.sum())} valeur(s) manquante(s) ou non numérique(s) (première : ligne {r + 2} du fichier, "
                f"colonne '{SIGNAL_NAMES[c]}'). Utilisez le point comme séparateur décimal."
            )
        values = sig.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise InputFormatError("Le fichier contient des valeurs infinies (inf).")

        if "window_id" in df.columns:
            wid = df["window_id"]
            if wid.isna().any():
                raise InputFormatError("La colonne window_id contient des valeurs vides.")
            groups = {}
            for pos, key in enumerate(wid.astype(str).tolist()):
                groups.setdefault(key, []).append(pos)
            wrong = {k: len(v) for k, v in groups.items() if len(v) != WINDOW_LENGTH}
            if wrong:
                sample = ", ".join(f"{k}: {n} lignes" for k, n in list(wrong.items())[:5])
                raise InputFormatError(
                    f"Chaque window_id doit comporter exactement {WINDOW_LENGTH} lignes. Problèmes : {sample}."
                )
            ids = list(groups.keys())
            X = np.stack([values[groups[k]] for k in ids])
        else:
            n_rows = values.shape[0]
            if n_rows % WINDOW_LENGTH != 0:
                raise InputFormatError(
                    f"Le fichier contient {n_rows} lignes ; ce nombre doit être un multiple de {WINDOW_LENGTH} "
                    f"(1 fenêtre = {WINDOW_LENGTH} lignes). Lignes en trop ou manquantes : {n_rows % WINDOW_LENGTH}."
                )
            X = values.reshape(n_rows // WINDOW_LENGTH, WINDOW_LENGTH, N_CHANNELS)
            ids = [str(i + 1) for i in range(X.shape[0])]
    else:
        raise InputFormatError(f"Extension '{ext}' non prise en charge. Formats acceptés : .csv, .txt, .npy.")

    if X.shape[0] == 0:
        raise InputFormatError("Aucune fenêtre trouvée dans le fichier.")
    if X.shape[0] > max_windows:
        raise InputFormatError(f"{X.shape[0]} fenêtres : maximum {max_windows} par fichier dans cette application.")
    if not np.isfinite(X).all():
        raise InputFormatError("Le tableau contient des NaN ou des valeurs infinies.")

    X = X.astype(np.float32)
    assert X.shape[1:] == (WINDOW_LENGTH, N_CHANNELS)
    info = {
        "filename": filename,
        "n_windows": int(X.shape[0]),
        "n_rows": int(X.shape[0] * WINDOW_LENGTH),
        "duration_s": float(X.shape[0] * WINDOW_LENGTH / SAMPLING_RATE_HZ),
        "extra_columns_ignored": extra,
    }
    return PreparedInput(X=X, window_ids=ids, warnings=_check_values(X), info=info)


def windows_to_dataframe(X: np.ndarray, with_window_id: bool = True) -> pd.DataFrame:
    """Convertit (n, 128, 9) en tableau 'une ligne = un instant' (format du fichier d'entrée)."""
    n = X.shape[0]
    df = pd.DataFrame(X.reshape(n * WINDOW_LENGTH, N_CHANNELS), columns=SIGNAL_NAMES)
    if with_window_id:
        df.insert(0, "window_id", np.repeat(np.arange(1, n + 1), WINDOW_LENGTH))
    return df
