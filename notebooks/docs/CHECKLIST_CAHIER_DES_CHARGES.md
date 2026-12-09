# Checklist de conformité au cahier des charges

Cochez après exécution complète du notebook sur vos données. La colonne « Où » renvoie aux sections du notebook (N°) ou aux livrables.

## Consignes générales

| ☐ | Exigence | Où |
|---|---|---|
| ☐ | ≥ 3 références scientifiques pertinentes | N°1.4, README §6, rapport §1 |
| ☐ | Décrire les données : provenance, format, volume, classes, exemples, distribution, prétraitements | N°4–9 |
| ☐ | Partitions officielles ; validation séparée par sujet ; pas de fuite | N°4, 6.2, 8 |
| ☐ | Entraîner les modèles, hyperparamètres ciblés, régularisation, surveillance du surapprentissage | N°10–15, 16–17 |
| ☐ | Courbes d'apprentissage ; Accuracy, Precision, Recall, F1 ; matrices de confusion ; exemples d'erreurs | N°11, 13, 15, 18, 19 |
| ☐ | Temps d'inférence et nombre de paramètres | N°10.3, 18.1 |
| ☐ | Application Streamlit avec le meilleur modèle, entrées invalides gérées, locale | `app.py`, N°20 |
| ☐ | Rapport structuré (intro/état de l'art ; dataset ; architectures/protocole ; résultats/erreurs/limites) | `docs/PLAN_RAPPORT.md` |

## Sujet 7 — exigences spécifiques

| ☐ | Exigence | Où |
|---|---|---|
| ☐ | Six activités, signaux temporels bruts (Inertial Signals) | N°4, 7 |
| ☐ | Normalisation à partir du seul ensemble d'entraînement | N°9 (`ChannelStandardScaler.fit(X_tr_raw)`) |
| ☐ | MLP sur signaux aplatis (1152) | N°10.5, 11 |
| ☐ | RNN simple sur séquences multivariées | N°12–13 |
| ☐ | LSTM sur séquences multivariées | N°14–15 |
| ☐ | ≥ 2 longueurs de fenêtre testées | N°16 (64/128/256 ; mode indiqué à l'exécution) |
| ☐ | ≥ 2 tailles de couche LSTM testées | N°17 (32/64/128) |
| ☐ | Comparaison des courbes d'apprentissage | N°16.7, 17.2, 18.2 |
| ☐ | Accuracy, F1 macro, matrice de confusion | N°11, 13, 15, 18 |
| ☐ | Streamlit : charger un fichier au format documenté | `docs/FORMAT_FICHIER.md`, `app.py` |
| ☐ | Streamlit : contrôler les dimensions | `har_utils.prepare_input` |
| ☐ | Streamlit : tracer les signaux | onglet « Analyse » |
| ☐ | Streamlit : activité prédite et scores des six classes | onglet « Analyse » |

## Exigences du brief détaillé

| ☐ | Exigence | Où |
|---|---|---|
| ☐ | Dimensions vérifiées à chaque étape | assertions N°4, 7, 8, 9, 16 |
| ☐ | Valeurs manquantes et anomalies | N°6.1 |
| ☐ | Même prétraitement val/test/Streamlit | `ChannelStandardScaler` partagé ; test N°20.4 |
| ☐ | Perte justifiée, Adam, Early Stopping, ModelCheckpoint, ReduceLROnPlateau | N°10.1, 10.3 |
| ☐ | Historiques conservés | `results/metrics/*_history.json` |
| ☐ | Tableau comparatif + graphique + analyse d'erreurs + activités difficiles | N°18, 19 |
| ☐ | Test officiel non utilisé pour régler (sélection sur validation) | N°18.3 |
| ☐ | Sauvegarde modèle + normaliseur + config + `requirements.txt` + README | N°20, README |
| ☐ | Mode de la section 16 (reconstruction ou repli) clairement déclaré dans le rapport | N°16.3 |

## Points d'honnêteté à vérifier avant le rendu

* ☐ Aucun chiffre du rapport ne provient d'un run `HAR_QUICK_TEST`.
* ☐ Les affirmations sur les « activités difficiles » sont confirmées par VOS matrices.
* ☐ Les limites (une graine, 21 sujets, reconstruction) sont écrites.
* ☐ Les références ont été ouvertes et vérifiées.
