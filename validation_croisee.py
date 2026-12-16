import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import StratifiedKFold

TAILLE = 224
LOT = 16
EPOQUES_TETE = 15
EPOQUES_FINE = 20
NB_PLIS = 5        # validation croisée en 5 parties

# Configurations comparées : (modèle, couches dégelées, taux d'apprentissage du fine-tuning)
CONFIGS = [
    ("mobilenet", 30, 1e-5),
    ("mobilenet", 50, 1e-4),
    ("efficientnet", 50, 1e-4),
]

# 1. Charger toutes les photos d'entraînement en mémoire (data/test n'est JAMAIS utilisé ici)
donnees = keras.utils.image_dataset_from_directory(
    "data/train", image_size=(TAILLE, TAILLE), batch_size=None, shuffle=False)
classes = donnees.class_names
X = np.array([image for image, _ in donnees])
y = np.array([etiquette for _, etiquette in donnees])
print(f"{len(X)} photos d'entraînement, classes : {classes}")


def construire_modele(nom):
    """Même architecture que dans entrainer.py."""
    augmentation = keras.Sequential([
        layers.RandomRotation(0.5),
        layers.RandomZoom(0.15),
        layers.RandomBrightness(0.15),
        layers.RandomContrast(0.15),
    ])
    if nom == "mobilenet":
        base = keras.applications.MobileNetV2(
            input_shape=(TAILLE, TAILLE, 3), include_top=False, weights="imagenet")
        pretraitement = keras.applications.mobilenet_v2.preprocess_input
    else:
        base = keras.applications.EfficientNetB0(
            input_shape=(TAILLE, TAILLE, 3), include_top=False, weights="imagenet")
        pretraitement = keras.applications.efficientnet.preprocess_input
    base.trainable = False

    entree = keras.Input(shape=(TAILLE, TAILLE, 3))
    x = augmentation(entree)
    x = pretraitement(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    sortie = layers.Dense(len(classes), activation="softmax")(x)
    return keras.Model(entree, sortie), base


def entrainer_et_valider(nom, couches, taux, X_tr, y_tr, X_val, y_val):
    """Entraîne sur X_tr (mêmes 2 phases que entrainer.py) et renvoie le score sur X_val."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(42)
    modele, base = construire_modele(nom)

    # poids par classe calculés sur la partie entraînement de ce pli
    comptes = np.bincount(y_tr, minlength=len(classes))
    poids = {i: len(y_tr) / (len(classes) * n) for i, n in enumerate(comptes)}

    # phase 1 : seule la couche de sortie apprend
    modele.compile(optimizer=keras.optimizers.Adam(1e-3),
                   loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    modele.fit(X_tr, y_tr, epochs=EPOQUES_TETE, batch_size=LOT,
               class_weight=poids, verbose=0)

    # phase 2 : fine-tuning des dernières couches
    base.trainable = True
    for couche in base.layers[:-couches]:
        couche.trainable = False
    modele.compile(optimizer=keras.optimizers.Adam(taux),
                   loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    modele.fit(X_tr, y_tr, epochs=EPOQUES_FINE, batch_size=LOT,
               class_weight=poids, verbose=0)

    return modele.evaluate(X_val, y_val, verbose=0)[1]


# 2. Découper en 5 plis stratifiés (chaque pli a la même proportion de chaque billet)
plis = StratifiedKFold(n_splits=NB_PLIS, shuffle=True, random_state=42)

# 3. Pour chaque configuration : 5 entraînements, 5 scores de validation
resultats = []
for nom, couches, taux in CONFIGS:
    scores = []
    for k, (i_tr, i_val) in enumerate(plis.split(X, y), start=1):
        score = entrainer_et_valider(nom, couches, taux,
                                     X[i_tr], y[i_tr], X[i_val], y[i_val])
        scores.append(score)
        print(f"  {nom}, {couches} couches, lr {taux:g} - pli {k}/{NB_PLIS} : {score:.1%}")
    moyenne, ecart = np.mean(scores), np.std(scores)
    resultats.append((f"{nom}\n{couches} couches, lr {taux:g}", moyenne, ecart))
    print(f"=> {nom}, {couches} couches, lr {taux:g} : {moyenne:.1%} ± {ecart:.1%}\n")

# 4. Tableau final
print("Résumé (moyenne ± écart-type sur les 5 plis) :")
for etiquette, moyenne, ecart in resultats:
    print(f"  {etiquette.replace(chr(10), ' - ')} : {moyenne:.1%} ± {ecart:.1%}")

with open("validation_croisee.csv", "w") as f:
    f.write("configuration;moyenne;ecart_type\n")
    for etiquette, moyenne, ecart in resultats:
        f.write(f"{etiquette.replace(chr(10), ' - ')};{moyenne:.3f};{ecart:.3f}\n")

# 5. Graphique
etiquettes = [r[0] for r in resultats]
moyennes = [r[1] for r in resultats]
ecarts = [r[2] for r in resultats]
plt.figure(figsize=(8, 5))
plt.bar(etiquettes, moyennes, yerr=ecarts, capsize=8, color="steelblue")
plt.ylim(0, 1)
plt.ylabel("Taux de bonnes réponses (validation)")
plt.title(f"Validation croisée en {NB_PLIS} plis (photos d'entraînement uniquement)")
plt.tight_layout()
plt.savefig("validation_croisee.png")
