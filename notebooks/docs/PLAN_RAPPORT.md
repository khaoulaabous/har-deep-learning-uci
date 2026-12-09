# Plan détaillé du rapport final (≈ 15–25 pages)

Structure imposée par le cahier des charges : introduction/état de l'art ; dataset ; architectures et protocole ; résultats, exigences du sujet 7, erreurs et limites. Les chiffres et figures à citer viennent de `results/` après exécution du notebook.

## 0. Page de garde, résumé (150 mots), table des matières

## 1. Introduction, problématique, objectifs, état de l'art
* Contexte HAR, applications ; problème de classification multiclasse de séries temporelles multivariées.
* Objectifs (les 5 du notebook, section 1.2) et contributions.
* État de l'art (≥ 3 références, voir README) : méthodes classiques (caractéristiques manuelles + SVM, Anguita 2013) → réseaux récurrents/CNN-LSTM (Ordóñez & Roggen 2016) → survey (Wang et al. 2019) ; LSTM (Hochreiter & Schmidhuber 1997).
* **À commenter** : pourquoi les signaux bruts plutôt que les 561 variables ; où se situe ce projet.

## 2. Présentation, exploration et prétraitement du dataset
* Provenance, protocole (30 volontaires, 50 Hz, fenêtres 128 / 50 %), format, volume (comparer aux dimensions affichées), classes.
* Les 9 signaux et leur signification physique (tableau 5.4, gravité par activité).
* Distribution des classes (fig. 01), exemples de signaux (fig. 02), statique vs dynamique et spectre (fig. 03).
* Contrôles de qualité (NaN, doublons, sujets disjoints).
* Partitions : officielles train/test ; **validation par sujet** (liste des sujets) ; normalisation z-score par canal sur le train (fig. 04) ; absence de fuite.
* **À commenter** : déséquilibre éventuel, échelles différentes des canaux, activités se ressemblant.

## 3. Architectures, choix techniques et protocole expérimental
* Théorie : MLP, RNN simple (gradient), LSTM (portes), métriques (formules section 10).
* Tableau des architectures (couches, paramètres) + justification des hyperparamètres (HP).
* Protocole commun : perte, Adam, clipnorm, Dropout/L2, Early Stopping, ReduceLROnPlateau, ModelCheckpoint, graine, sélection sur validation, test utilisé une seule fois.
* **Méthode de l'étude des fenêtres** : diagnostic de reconstruction (taux de liaison, écart), chaînage en segments, re-découpage, labellisation, limites. Indiquer **le mode réellement exécuté**.
* Étude des tailles LSTM (32/64/128), formule des paramètres.
* Application Streamlit : architecture, format documenté, validation, prétraitement partagé (`har_utils.py`).

## 4. Résultats et comparaison chiffrée
* 4.1 Chaque modèle : courbes (figs. 05–07), métriques, matrice de confusion.
* 4.2 Tableau comparatif des 3 architectures + graphique (fig. 12) + courbes (fig. 13) : Accuracy, F1 macro, précision, rappel, paramètres, temps d'entraînement, inférence.
* 4.3 Longueurs de fenêtre : tableau, courbes (fig. 08), confusions (fig. 09), interprétation et réserves (jeux de test différents).
* 4.4 Tailles LSTM : tableau, courbes (fig. 10), coût (fig. 11), rendements décroissants.
* 4.5 Sélection du meilleur modèle (validation) et performance finale sur le test.
* 4.6 (si exécuté) robustesse multi-graines.
* **Réponse point par point aux exigences du sujet 7** : renvoyer à la checklist.

## 5. Analyse des erreurs et limites
* Confusions dominantes, F1 par classe (fig. 14), erreurs statiques vs dynamiques, assis/debout, escaliers.
* Exemples d'erreurs (fig. 15), confiance en cas d'erreur, variabilité par sujet.
* Limites : 21 sujets, un seul smartphone/position, une graine, reconstruction des fenêtres, signaux prétraités.

## 6. Application Streamlit
* Captures d'écran : page d'accueil, prédiction avec graphique de probabilités, signaux, rejet d'un fichier invalide.
* Test de bout en bout (section 20.4).

## 7. Conclusion et perspectives
CNN-LSTM, BiLSTM, attention, augmentation de données, validation croisée par sujet, TFLite.

## Annexes
Hyperparamètres complets (`config.json`), arborescence, extraits de code, bibliographie (format uniforme avec DOI/lien).

## Conseils de présentation orale
Préparez les réponses à : pourquoi séparer par sujet ? pourquoi normaliser sur le train seul ? pourquoi F1 macro ? pourquoi l'Early Stopping surveille la validation et non le test ? que montre l'étude des fenêtres et quelles sont ses limites ? pourquoi le LSTM aurait/n'aurait pas dû gagner selon vos chiffres ?
