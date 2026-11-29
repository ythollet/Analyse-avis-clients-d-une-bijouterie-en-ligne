# Analyse des avis clients d’une bijouterie en ligne

Peut-on repérer automatiquement un avis négatif et comprendre ce qui a déplu au client ? Ce projet répond à ces deux questions à partir de **1 848 avis annotés en français**. Sur les **370 avis réservés au test**, le classifieur obtient un **F1 macro de 0,875**.

**Réalisation individuelle · Yanis Thollet**

Le sujet a été attribué à un groupe universitaire. J’ai réalisé seul l’intégralité de l’analyse, de la préparation des textes à l’interprétation des résultats, et écrit le notebook.

[Consulter le notebook et ses résultats](./script.ipynb)

## Prédire le sentiment d’un avis

Le modèle utilise le corps de l’avis. Les textes sont lemmatisés avec spaCy en conservant les négations, qui changent le sens d’expressions comme « pas reçu ». Un pipeline scikit-learn combine une représentation TF-IDF des mots et des paires de mots avec une régression logistique.

Le découpage réserve 80 % des avis à l’entraînement et 20 % au test. Le notebook utilise une validation croisée à cinq plis sur l’entraînement avec une seule configuration d’hyperparamètres. Le score annoncé ci-dessus est calculé sur le jeu de test. Le F1 macro donne le même poids aux avis positifs et négatifs.

| Classe | Avis de test | Précision | Rappel | F1 |
| --- | ---: | ---: | ---: | ---: |
| Négatif | 190 | 0,87 | 0,89 | 0,88 |
| Positif | 180 | 0,89 | 0,86 | 0,87 |

## Comprendre les motifs

Une factorisation en matrices non négatives (NMF) extrait 20 thèmes à partir des avis d’entraînement. Les mots « recevoir », « colis » et « jamais recevoir » font par exemple ressortir les problèmes de livraison. La dernière cellule du notebook applique les deux analyses à « colis jamais recu » et affiche le sentiment prédit (*négatif*) ainsi que le poids des thèmes.

## Reproduire l’analyse

Depuis la racine du dépôt, dans un environnement Python dédié, installer les bibliothèques et ouvrir le notebook avec le même environnement Python.

```bash
python -m pip install jupyterlab pandas numpy scikit-learn spacy emoji matplotlib
python -m jupyterlab script.ipynb
```

Exécuter les cellules dans l’ordre. La cellule spaCy télécharge le modèle français `fr_core_news_sm`. Le fichier `avis_annotés.csv` se trouve à côté du notebook.
