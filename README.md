# Reconnaissance des activités humaines (UCI HAR) — Projet Deep Learning

Classification de six activités (WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING) à partir des **signaux inertiels bruts** d'un smartphone, avec trois architectures (MLP, RNN simple, LSTM), une étude des longueurs de fenêtre, une étude des tailles de couche LSTM et une application Streamlit.

> Aucun résultat chiffré n'est écrit dans ce dépôt : toutes les métriques sont calculées à l'exécution du notebook sur **votre** dataset et sauvegardées dans `results/`.

## Structure du projet

```text
Deep_Learning_HAR/
├── UCI HAR Dataset/                  # données (non fournies ici)
├── notebooks/
│   └── 01_HAR_Deep_Learning_Project.ipynb
├── models/                           # créé par le notebook (section 20)
│   ├── best_model.keras              # meilleur modèle (choisi sur la VALIDATION)
│   ├── scaler.json / scaler.pkl      # normaliseur (statistiques du train)
│   ├── config.json                   # classes, forme d'entrée, versions, métriques
│   └── mlp.keras, rnn.keras, lstm_*.keras, lstm64_win*_*.keras
├── results/
│   ├── figures/                      # PNG des figures du rapport
│   ├── metrics/                      # historiques d'entraînement (JSON), résumé de tous les modèles
│   ├── comparison/                   # tableaux CSV (3 architectures, fenêtres, tailles LSTM)
│   └── sample_inputs/                # fichiers d'exemple au format de l'application
├── cache/                            # tenseurs en cache (.npz) pour accélérer les rechargements
├── har_utils.py                      # code partagé notebook / application
├── app.py                            # application Streamlit
├── requirements.txt
├── README.md
├── docs/ (FORMAT_FICHIER.md, PLAN_RAPPORT.md, CHECKLIST_CAHIER_DES_CHARGES.md)
└── rapport/
```

## 1. Exécuter le notebook (Google Colab)

1. Placez le dossier `Deep_Learning_HAR/` dans `MyDrive` avec `UCI HAR Dataset/` à l'intérieur.
2. Importez `notebooks/01_HAR_Deep_Learning_Project.ipynb` dans Colab, puis *Exécution → Modifier le type d'exécution → GPU*.
3. Adaptez si besoin `DRIVE_PROJECT_DIR` dans la cellule 2.2 (seule cellule à modifier).
4. *Exécution → Tout exécuter* (ou cellule par cellule). Le notebook écrit lui-même `har_utils.py`, `app.py` et `requirements.txt` dans le dossier du projet.
5. Les modèles déjà entraînés sont rechargés au lieu d'être réentraînés ; `FORCE_RETRAIN = True` force un nouvel entraînement.

Option `RUN_MULTI_SEED = True` (section 18.4) : répète les trois architectures avec d'autres graines pour chiffrer la variabilité.

## 2. Lancer l'application Streamlit en local

Copiez sur votre ordinateur (depuis Drive) : `app.py`, `har_utils.py`, `requirements.txt`, le dossier `models/` et, si vous voulez les exemples, `results/sample_inputs/`.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Ouvrez ensuite l'adresse affichée (par défaut http://localhost:8501). Variables facultatives : `HAR_MODELS_DIR`, `HAR_SAMPLES_DIR`.

**Compatibilité** : le modèle `.keras` doit être chargé avec une version de TensorFlow de même série (voir `models/config.json`, clé `tensorflow_version`) ; l'application affiche un avertissement en cas d'écart.

## 3. Format de fichier accepté

Voir `docs/FORMAT_FICHIER.md` (également affiché dans l'onglet « Format attendu » de l'application). En résumé : un CSV avec 9 colonnes nommées, une ligne par instant, 128 lignes consécutives par fenêtre, en g et rad/s, **non normalisé**.

## 4. Test rapide de la chaîne (sans attendre l'entraînement)

`HAR_QUICK_TEST=1` (variable d'environnement avant de lancer le notebook) réduit l'entraînement à 2 époques et écrit dans `models_quicktest/` et `results_quicktest/`, sans toucher à vos vrais résultats. **Ces résultats n'ont aucune valeur scientifique.**

## 5. Erreurs fréquentes

| Message | Cause | Solution |
|---|---|---|
| `Dataset introuvable ... Inertial Signals` | chemin ou dossier imbriqué | corriger `DRIVE_PROJECT_DIR` |
| `Impossible de charger le modèle` (app) | `models/` incomplet | exécuter la section 20 et copier `models/` |
| `Fichier refusé : Colonnes manquantes` | en-tête absent ou mal nommé | voir `docs/FORMAT_FICHIER.md` |
| avertissement « accélérations en m/s² » | mauvaise unité | diviser par 9,80665 |
| erreur de désérialisation du `.keras` | version de TensorFlow trop différente | installer la version indiquée dans `config.json` |

## 6. Références

1. Anguita, Ghio, Oneto, Parra, Reyes-Ortiz (2013). *A Public Domain Dataset for Human Activity Recognition Using Smartphones.* ESANN, pp. 437–442. https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf
2. UCI Machine Learning Repository — *Human Activity Recognition Using Smartphones.* https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
3. Ordóñez, Roggen (2016). *Deep Convolutional and LSTM Recurrent Neural Networks for Multimodal Wearable Activity Recognition.* Sensors 16(1):115. DOI 10.3390/s16010115
4. Hochreiter, Schmidhuber (1997). *Long Short-Term Memory.* Neural Computation 9(8):1735–1780. DOI 10.1162/neco.1997.9.8.1735
5. Wang, Chen, Hao, Peng, Hu (2019). *Deep learning for sensor-based activity recognition: A survey.* Pattern Recognition Letters 119:3–11. DOI 10.1016/j.patrec.2018.02.010

À vérifier par vos soins avant le rendu final.
