# Format du fichier de mesures accepté par l'application

Le modèle a été entraîné sur des **fenêtres de 128 échantillons** (2,56 s à 50 Hz) décrites par **9 signaux**. Un fichier qui ne respecte pas ce format est **rejeté** avec un message explicatif : l'application ne peut pas prédire à partir d'un fichier arbitraire.

## Les 9 signaux (noms exacts des colonnes)

| Colonne | Capteur | Contenu | Unité |
|---|---|---|---|
| `body_acc_x`, `body_acc_y`, `body_acc_z` | accéléromètre | accélération du corps, **gravité retirée** (filtre passe-bas de Butterworth, coupure 0,3 Hz dans UCI HAR) | g |
| `body_gyro_x`, `body_gyro_y`, `body_gyro_z` | gyroscope | vitesse angulaire | rad/s |
| `total_acc_x`, `total_acc_y`, `total_acc_z` | accéléromètre | accélération **totale** (gravité incluse) | g |

L'ordre des colonnes dans le fichier est libre (l'application les réordonne), la casse est ignorée.

## Option 1 — fichier texte (.csv, .txt)

* Une **ligne d'en-tête** obligatoire avec les 9 noms ci-dessus.
* **Une ligne = un instant** (échantillon à 50 Hz). **Une fenêtre = 128 lignes consécutives** dans l'ordre chronologique.
* Nombre de lignes = **multiple de 128** (N fenêtres → 128 × N lignes), maximum 300 fenêtres.
* Variante : colonne `window_id` ; chaque identifiant doit avoir exactement 128 lignes (l'ordre des fenêtres est alors celui de première apparition).
* Séparateur détecté automatiquement (`,` `;` tabulation, espace), point décimal. Colonnes supplémentaires (ex. `time`) ignorées.

Exemple (extrait) :

```csv
window_id,body_acc_x,body_acc_y,body_acc_z,body_gyro_x,body_gyro_y,body_gyro_z,total_acc_x,total_acc_y,total_acc_z
1,0.0002,-0.0211,-0.0113,0.0301,0.0066,0.0229,1.0126,-0.1234,0.1029
1,0.0010,-0.0206,-0.0170,0.0204,0.0126,0.0161,1.0128,-0.1232,0.1021
... (126 autres lignes pour la fenêtre 1, puis la fenêtre 2, etc.)
```

(Les valeurs ci-dessus illustrent seulement le format.)

## Option 2 — fichier NumPy (.npy)

Tableau numérique de forme `(128, 9)` (une fenêtre) ou `(N, 128, 9)`, avec les canaux dans **l'ordre du tableau ci-dessus** (body_acc, body_gyro, total_acc). Une forme `(N, 9, 128)` est détectée et refusée avec l'indication de transposer.

## Contrôles effectués par l'application

1. extension reconnue ; fichier non vide, lisible ;
2. présence des 9 colonnes ; valeurs numériques, sans manquant ni infini ;
3. nombre de lignes multiple de 128 (ou 128 lignes par `window_id`) ; forme `.npy` correcte ;
4. plausibilité physique (avertissements, non bloquants) : norme de `total_acc` proche de 1 g (détecte les m/s²), amplitude de `body_acc` et du gyroscope (détecte des degrés/s).

## À ne pas faire

* **Ne normalisez pas** vos données : l'application applique elle-même la normalisation de l'entraînement (`models/scaler.json`).
* N'utilisez pas une autre fréquence d'échantillonnage que 50 Hz sans rééchantillonner.
* Fournissez `body_acc` avec la gravité retirée comme dans UCI HAR ; l'application ne recalcule rien.

## Limites

Six classes seulement ; toute autre activité sera forcément rangée dans l'une des six. Performances garanties uniquement pour des données de nature UCI HAR (smartphone à la taille). Les probabilités softmax ne sont pas nécessairement calibrées.

Des fichiers d'exemple conformes (extraits du jeu de test) sont écrits dans `results/sample_inputs/` par la section 20.2 du notebook.
