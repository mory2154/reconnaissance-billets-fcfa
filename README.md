# Reconnaissance de billets FCFA sur une photo

Le client prend un billet BCEAO en photo avec son téléphone, et le programme donne sa valeur, par exemple « Billet de 5 000 F ». Si le modèle n'est pas assez sûr de lui, il répond « Reprends la photo ».

- **Billets reconnus :** 500, 1 000, 2 000, 5 000 et 10 000 F
- **Modèle retenu :** EfficientNetB0 pré-entraîné sur ImageNet, puis ajusté (fine-tuning) sur nos photos. Il a été choisi par validation croisée en 5 plis, sans regarder les photos de test.
- **Résultats :** 84,9 % ± 3,3 % en validation croisée et 88 % de bonnes réponses sur 50 photos de test

Le détail des résultats est dans **[RESULTATS.md](RESULTATS.md)**.

---

## 1. Installation

Le projet a été testé avec Python 3.11 et TensorFlow 2.22, sous Windows, sur processeur (CPU).

```bash
git clone https://github.com/mory2154/reconnaissance-billets-fcfa.git
cd reconnaissance-billets-fcfa

py -3.11 -m venv venv
source venv/Scripts/activate      # Git Bash (Windows)
# venv\Scripts\activate           # Invite de commandes (Windows)
# source venv/bin/activate        # Linux / Mac

pip install -r requirements.txt
```

## 2. Reconnaître un billet

```bash
python predire.py photo.jpg
```

Exemples de sortie :

```
Billet de 5 000 F  (confiance 97%)
Reprends la photo  (confiance trop faible : 52%)
```

Si le nom du fichier contient des espaces, il faut le mettre entre guillemets : `python predire.py "ma photo.jpg"`.

Le modèle entraîné (`modele_efficientnet.keras`) et l'ordre des classes (`classes.txt`) sont fournis dans le dépôt. Il n'y a donc rien à ré-entraîner pour utiliser `predire.py`.

## 3. Refaire tout le projet

| Étape | Commande | Ce qu'elle fait |
|---|---|---|
| 1. Préparer les données | `python preparer_donnees.py` | Répartit les photos de `data/brut/` en `data/train/` et `data/test/` (10 photos de test par billet) |
| 2. Choisir le modèle | `python validation_croisee.py` | Compare 3 configurations par validation croisée en 5 plis, sur `data/train` uniquement |
| 3. Entraîner | `python entrainer.py efficientnet` | Entraîne le modèle retenu sur tout `data/train` et crée `modele_efficientnet.keras`, `classes.txt` et `courbes_efficientnet.png` |
| 4. Évaluer | `python evaluer.py efficientnet` | Calcule le taux de bonnes réponses sur le test et crée la matrice de confusion et la planche des erreurs |
| 5. Prédire | `python predire.py photo.jpg` | Donne la valeur d'un billet sur une photo |

Pour entraîner et évaluer le modèle de comparaison, remplacez `efficientnet` par `mobilenet` dans les étapes 3 et 4.

Les photos brutes du téléphone (`data/brut/`) ne sont pas dans le dépôt, car elles sont trop lourdes. Les photos déjà réparties et réduites à 640 px (`data/train/` et `data/test/`) y sont.

## 4. Organisation du dépôt

```
reconnaissance-billets-fcfa/
├── data/
│   ├── train/   500/ 1000/ 2000/ 5000/ 10000/   119 photos (entraînement)
│   └── test/    500/ 1000/ 2000/ 5000/ 10000/    50 photos (test, 10 par billet)
├── creer_dossiers.py        crée l'arborescence data/
├── preparer_donnees.py      répartit les photos entre entraînement et test
├── validation_croisee.py    choix du modèle par validation croisée en 5 plis
├── entrainer.py             entraîne EfficientNetB0 ou MobileNetV2
├── evaluer.py               évalue sur les photos de test
├── predire.py               python predire.py photo.jpg
├── modele_efficientnet.keras modèle retenu
├── modele_mobilenet.keras   modèle de comparaison
├── classes.txt              ordre des classes du modèle
├── *.png, *.csv             courbes, matrices de confusion, erreurs, validation croisée
├── requirements.txt
├── README.md
└── RESULTATS.md             page de résultats
```

## 5. Méthode en bref

1. **Données :** 173 photos prises au téléphone (recto et verso, plusieurs lumières et plusieurs fonds). 4 photos presque noires ont été écartées automatiquement, ce qui laisse 169 photos : 119 pour l'entraînement et 50 pour le test (10 par billet). Les photos de test ne servent jamais à l'entraînement.
2. **Choix du modèle :** 3 configurations (MobileNetV2 et EfficientNetB0) ont été comparées par validation croisée en 5 plis sur les photos d'entraînement. C'est EfficientNetB0 qui a été retenu.
3. **Modèle :** EfficientNetB0 pré-entraîné sur ImageNet. On entraîne d'abord la couche de sortie seule, puis on ajuste les 50 dernières couches du modèle.
4. **Augmentation de données :** rotation jusqu'à ±180°, zoom, luminosité et contraste. Elle n'est appliquée que pendant l'entraînement.
5. **Décision :** si la probabilité la plus haute est inférieure à 70 %, le programme répond « Reprends la photo ».

Le choix du modèle, la validation croisée, les 3 erreurs expliquées et les limites sont détaillés dans **[RESULTATS.md](RESULTATS.md)**.

## 6. Contraintes respectées

- Travail individuel, en Python.
- Aucun LLM ni aucune API payante dans la solution : seulement TensorFlow/Keras, scikit-learn, Pillow et matplotlib.
