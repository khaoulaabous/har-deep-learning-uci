# -*- coding: utf-8 -*-
"""
Application Streamlit - Reconnaissance des activités humaines (UCI HAR)
=======================================================================
Lancement :   streamlit run app.py

Pré-requis : avoir exécuté la section 20 du notebook, qui produit dans models/ :
    best_model.keras   (meilleur modèle, choisi sur la VALIDATION)
    scaler.json        (moyenne / écart-type par canal, calculés sur le train)
    config.json        (métadonnées : classes, fenêtre, versions, métriques)
"""
from __future__ import annotations

import io
import json
import os
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from har_utils import (FORMAT_DOC_MD, MAX_WINDOWS, N_CHANNELS, SAMPLING_RATE_HZ,
                       SIGNAL_NAMES, WINDOW_LENGTH, ChannelStandardScaler,
                       InputFormatError, prepare_input)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("HAR_MODELS_DIR", BASE_DIR / "models"))
SAMPLES_DIR = Path(os.environ.get("HAR_SAMPLES_DIR", BASE_DIR / "results" / "sample_inputs"))

ACCENT = "#0072B2"
GREY = "#B8BEC6"
AXIS_COLORS = ["#0072B2", "#D55E00", "#009E73"]       # x, y, z (palette lisible par daltoniens)
CLASS_LABELS_FR = {
    "WALKING": "Marche", "WALKING_UPSTAIRS": "Montée d'escaliers",
    "WALKING_DOWNSTAIRS": "Descente d'escaliers", "SITTING": "Position assise",
    "STANDING": "Position debout", "LAYING": "Position allongée",
}

st.set_page_config(page_title="HAR - Reconnaissance d'activités", page_icon=None, layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1250px;}
      .pred-card {border: 1px solid #d9dee5; border-left: 6px solid #0072B2; border-radius: 8px;
                  padding: 1rem 1.2rem; background: rgba(0,114,178,0.06);}
      .pred-card h2 {margin: 0 0 .2rem 0; font-size: 1.7rem;}
      .pred-card p {margin: 0; opacity: .8;}
      .small {font-size: .85rem; opacity: .75;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Chargement des artefacts (mis en cache)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement du modèle...")
def load_artifacts(models_dir: str):
    models_dir = Path(models_dir)
    model_path = models_dir / "best_model.keras"
    config_path = models_dir / "config.json"
    if not model_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(
            f"Fichiers introuvables dans {models_dir} (best_model.keras, config.json). "
            "Exécutez d'abord la section 20 du notebook."
        )
    from tensorflow import keras
    model = keras.models.load_model(model_path)
    scaler = ChannelStandardScaler.load(models_dir / "scaler.json", models_dir / "scaler.pkl")
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    return model, scaler, config


def predict_proba(model, scaler, X_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MÊME prétraitement qu'à l'entraînement : normalisation par le scaler du train."""
    X_norm = scaler.transform(X_raw)
    expected = tuple(model.input_shape[1:])
    if tuple(X_norm.shape[1:]) != expected:
        raise InputFormatError(f"Forme {X_norm.shape[1:]} incompatible avec le modèle (attendu {expected}).")
    proba = np.asarray(model.predict(X_norm, verbose=0), dtype=np.float64)
    return proba, X_norm


# --------------------------------------------------------------------------
# Graphiques
# --------------------------------------------------------------------------
def plot_signals(window: np.ndarray, title: str = "") -> plt.Figure:
    t = np.arange(WINDOW_LENGTH) / SAMPLING_RATE_HZ
    groups = [("total_acc", "Accélération totale (g)"), ("body_acc", "Accélération du corps (g)"),
              ("body_gyro", "Gyroscope (rad/s)")]
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    for ax, (prefix, label) in zip(axes, groups):
        for k, axis in enumerate("xyz"):
            ax.plot(t, window[:, SIGNAL_NAMES.index(f"{prefix}_{axis}")], color=AXIS_COLORS[k],
                    lw=1.3, label=axis)
        ax.set_ylabel(label, fontsize=9)
        ax.grid(alpha=.25)
        ax.legend(loc="upper right", ncol=3, fontsize=8, frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[-1].set_xlabel("Temps (s)")
    if title:
        axes[0].set_title(title, fontsize=11)
    fig.tight_layout()
    return fig


def plot_probabilities(proba: np.ndarray, class_names: list[str]) -> plt.Figure:
    order = np.argsort(proba)                       # tri croissant -> barre max en haut
    colors = [ACCENT if i == int(np.argmax(proba)) else GREY for i in order]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bars = ax.barh([class_names[i] for i in order], proba[order] * 100, color=colors)
    for b, p in zip(bars, proba[order]):
        ax.text(b.get_width() + 1, b.get_y() + b.get_height() / 2, f"{p * 100:.1f} %", va="center", fontsize=9)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Probabilité (%)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def plot_timeline(proba_all: np.ndarray, class_names: list[str]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.stackplot(np.arange(1, len(proba_all) + 1), proba_all.T * 100, labels=class_names,
                 colors=["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00", "#CC79A7"])
    ax.set_xlabel("Numéro de fenêtre")
    ax.set_ylabel("Probabilité (%)")
    ax.set_xlim(1, max(2, len(proba_all)))
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Chargement des artefacts
# --------------------------------------------------------------------------
try:
    model, scaler, config = load_artifacts(str(MODELS_DIR))
except Exception as exc:                                   # noqa: BLE001
    st.title("Reconnaissance des activités humaines")
    st.error(f"Impossible de charger le modèle : {exc}")
    st.info("Placez `best_model.keras`, `scaler.json` et `config.json` dans le dossier `models/` "
            "(générés par la section 20 du notebook), puis relancez l'application.")
    st.stop()

CLASS_NAMES = config.get("class_names", [])
if len(CLASS_NAMES) != 6:
    st.error("config.json invalide : 'class_names' doit contenir 6 classes.")
    st.stop()

# --------------------------------------------------------------------------
# Barre latérale
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Modèle déployé")
    st.write(f"**{config.get('best_model_label', config.get('best_model_name', 'modèle'))}**")
    st.caption(f"Sélection : {config.get('selection_rule', 'F1-score macro sur la validation')}")
    st.write(f"Paramètres : **{config.get('n_parameters', '?'):,}**".replace(",", " "))
    m = config.get("test_metrics", {})
    if m:
        c1, c2 = st.columns(2)
        c1.metric("Accuracy (test)", f"{m.get('accuracy', float('nan')) * 100:.1f} %")
        c2.metric("F1 macro (test)", f"{m.get('f1_macro', float('nan')) * 100:.1f} %")
    st.divider()
    st.caption(f"Entrée du modèle : {WINDOW_LENGTH} instants x {N_CHANNELS} canaux ({WINDOW_LENGTH / SAMPLING_RATE_HZ:.2f} s à {SAMPLING_RATE_HZ} Hz).")
    try:
        import tensorflow as tf
        trained = config.get("tensorflow_version", "")
        if trained and trained.split(".")[:2] != tf.__version__.split(".")[:2]:
            st.warning(f"Modèle entraîné avec TensorFlow {trained}, version locale {tf.__version__}.")
    except Exception:                                      # noqa: BLE001
        pass

st.title("Reconnaissance des activités humaines")
st.caption("Signaux inertiels d'un smartphone (accéléromètre + gyroscope) - jeu de données UCI HAR - réseaux de neurones")

tab_pred, tab_format, tab_about = st.tabs(["Analyse d'un fichier", "Format attendu", "À propos"])

# --------------------------------------------------------------------------
# Onglet 1 : analyse
# --------------------------------------------------------------------------
with tab_pred:
    left, right = st.columns([3, 2])
    with left:
        uploaded = st.file_uploader("Fichier de mesures (.csv, .txt ou .npy)", type=["csv", "txt", "npy"],
                                    help="Format détaillé dans l'onglet « Format attendu ».")
    sample_files = sorted(SAMPLES_DIR.glob("*.csv")) if SAMPLES_DIR.is_dir() else []
    with right:
        sample_name = None
        if sample_files:
            sample_name = st.selectbox("... ou un exemple issu du jeu de test", ["(aucun)"] + [p.name for p in sample_files])
            if sample_name == "(aucun)":
                sample_name = None

    raw, filename = None, None
    if uploaded is not None:
        raw, filename = uploaded.getvalue(), uploaded.name
    elif sample_name is not None:
        raw, filename = (SAMPLES_DIR / sample_name).read_bytes(), sample_name

    if raw is None:
        st.info("Chargez un fichier ou choisissez un exemple pour lancer la prédiction. "
                "Consultez l'onglet « Format attendu » pour préparer vos données.")
    else:
        try:
            prepared = prepare_input(raw, filename)
        except InputFormatError as exc:
            st.error("Fichier refusé")
            st.markdown(f"```\n{exc}\n```")
            st.stop()
        except Exception as exc:                           # noqa: BLE001
            st.error(f"Erreur inattendue pendant la lecture du fichier : {exc}")
            with st.expander("Détails techniques"):
                st.code(traceback.format_exc())
            st.stop()

        info = prepared.info
        st.success(f"Fichier valide : {info['n_windows']} fenêtre(s) de {WINDOW_LENGTH} x {N_CHANNELS} "
                   f"({info['n_rows']} lignes, {info['duration_s']:.1f} s de signal).")
        if info["extra_columns_ignored"]:
            st.caption("Colonnes ignorées : " + ", ".join(info["extra_columns_ignored"]))
        for w in prepared.warnings:
            st.warning(w)

        try:
            proba_all, X_norm = predict_proba(model, scaler, prepared.X)
        except Exception as exc:                           # noqa: BLE001
            st.error(f"Échec de la prédiction : {exc}")
            with st.expander("Détails techniques"):
                st.code(traceback.format_exc())
            st.stop()

        n_win = prepared.X.shape[0]
        idx = 0
        if n_win > 1:
            idx = st.slider("Fenêtre à inspecter", 1, n_win, 1) - 1
        proba = proba_all[idx]
        k = int(np.argmax(proba))

        col_a, col_b = st.columns([1, 1])
        with col_a:
            st.markdown(
                f"""<div class="pred-card"><p>Activité prédite (fenêtre {prepared.window_ids[idx]})</p>
                <h2>{CLASS_LABELS_FR.get(CLASS_NAMES[k], CLASS_NAMES[k])}</h2>
                <p>{CLASS_NAMES[k]} - confiance {proba[k] * 100:.1f} %</p></div>""",
                unsafe_allow_html=True,
            )
            if proba[k] < 0.6:
                st.info("Confiance inférieure à 60 % : prédiction incertaine (activité atypique, "
                        "autre téléphone ou autre position que dans UCI HAR).")
            scores = pd.DataFrame({"Classe": CLASS_NAMES, "Score (probabilité)": np.round(proba, 4),
                                   "Pourcentage": [f"{p * 100:.2f} %" for p in proba]})
            st.dataframe(scores.sort_values("Score (probabilité)", ascending=False), hide_index=True,
                         width="stretch")
        with col_b:
            fig = plot_probabilities(proba, CLASS_NAMES)
            st.pyplot(fig, clear_figure=True)

        st.subheader("Signaux temporels de la fenêtre")
        fig = plot_signals(prepared.X[idx], title=f"Fenêtre {prepared.window_ids[idx]} - {WINDOW_LENGTH} échantillons à {SAMPLING_RATE_HZ} Hz")
        st.pyplot(fig, clear_figure=True)

        if n_win > 1:
            st.subheader("Synthèse sur toutes les fenêtres")
            pred_idx = proba_all.argmax(axis=1)
            table = pd.DataFrame({"Fenêtre": prepared.window_ids,
                                  "Activité prédite": [CLASS_NAMES[i] for i in pred_idx],
                                  "Confiance (%)": np.round(proba_all.max(axis=1) * 100, 1)})
            c1, c2 = st.columns([2, 3])
            with c1:
                st.dataframe(table, hide_index=True, width="stretch", height=320)
                counts = table["Activité prédite"].value_counts().rename_axis("Activité").reset_index(name="Fenêtres")
                st.dataframe(counts, hide_index=True, width="stretch")
            with c2:
                st.pyplot(plot_timeline(proba_all, CLASS_NAMES), clear_figure=True)
            st.download_button("Télécharger les prédictions (CSV)", table.to_csv(index=False).encode("utf-8"),
                               file_name="predictions_har.csv", mime="text/csv")

        with st.expander("Contrôle du prétraitement (identique à l'entraînement)"):
            st.write(f"Forme brute : `{prepared.X.shape}` -> forme envoyée au modèle : `{X_norm.shape}`.")
            st.write("Normalisation : (x - moyenne_canal) / écart-type_canal, avec les statistiques calculées "
                     "sur l'ensemble d'entraînement uniquement (`models/scaler.json`).")
            st.dataframe(pd.DataFrame({"canal": SIGNAL_NAMES, "moyenne (train)": scaler.mean_.round(5),
                                       "écart-type (train)": scaler.std_.round(5),
                                       "moyenne de la fenêtre après normalisation": X_norm[idx].mean(axis=0).round(3)}),
                         hide_index=True, width="stretch")

# --------------------------------------------------------------------------
# Onglet 2 : format
# --------------------------------------------------------------------------
with tab_format:
    st.markdown(FORMAT_DOC_MD)
    example = pd.DataFrame(np.zeros((3, N_CHANNELS)), columns=SIGNAL_NAMES)
    st.caption("Aperçu de l'en-tête attendu (les valeurs ci-dessous sont fictives) :")
    st.dataframe(example, hide_index=True, width="stretch")
    st.caption(f"... suivi de {WINDOW_LENGTH - 3} autres lignes pour compléter une fenêtre de {WINDOW_LENGTH} instants.")

# --------------------------------------------------------------------------
# Onglet 3 : à propos
# --------------------------------------------------------------------------
with tab_about:
    st.markdown(
        f"""
**Données d'entraînement** : UCI HAR (Anguita et al., 2013) - 30 volontaires, smartphone porté à la taille,
signaux inertiels à {SAMPLING_RATE_HZ} Hz découpés en fenêtres de {WINDOW_LENGTH} échantillons.

**Limites à connaître**
* Le modèle ne reconnaît que **6 activités**. Toute autre activité sera forcément classée dans l'une de ces six classes.
* Les performances ne sont garanties que pour des données **de même nature** (smartphone à la taille, mêmes unités,
  même prétraitement des signaux). Un autre téléphone, une autre position ou une autre fréquence d'échantillonnage
  peuvent dégrader fortement les résultats.
* Le canal `body_acc` doit être obtenu comme dans UCI HAR (gravité retirée par filtre passe-bas) : l'application
  ne recalcule rien, elle exige les 9 signaux déjà prêts.
* Les probabilités affichées sont celles de la sortie softmax ; elles ne sont pas nécessairement bien calibrées.
        """
    )
    if config:
        with st.expander("Contenu de config.json"):
            st.json(config)
