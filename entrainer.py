import os
import sys
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers

# Choix du modèle : python entrainer.py mobilenet   ou   python entrainer.py efficientnet
NOM = sys.argv[1] if len(sys.argv) > 1 else "efficientnet"

TAILLE = 224          # taille d'entrée des deux modèles
LOT = 16              # nombre d'images par lot (batch)
EPOQUES_TETE = 15     # phase 1 : seule la couche de sortie apprend
EPOQUES_FINE = 20     # phase 2 : on ajuste aussi la fin du modèle pré-entraîné
COUCHES_DEGELEES = 50 # nombre de couches du modèle pré-entraîné ré-entraînées en phase 2

keras.utils.set_random_seed(42)   # résultats reproductibles

# 1. Charger toutes les photos d'entraînement (data/test n'est jamais utilisé ici)
train = keras.utils.image_dataset_from_directory(
    "data/train", seed=42, image_size=(TAILLE, TAILLE), batch_size=LOT)
classes = train.class_names
print("Classes :", classes)

# 2. Poids par classe : compense le fait que certains billets ont moins de photos
nb_photos = [len([f for f in os.listdir(f"data/train/{c}") if f.endswith(".jpg")])
             for c in classes]
total = sum(nb_photos)
poids = {i: total / (len(classes) * n) for i, n in enumerate(nb_photos)}

# 3. Augmentation de données (active seulement pendant l'entraînement)
augmentation = keras.Sequential([
    layers.RandomRotation(0.5),          # jusqu'à ±180° : billet dans tous les sens
    layers.RandomZoom(0.15),             # billet plus ou moins proche
    layers.RandomBrightness(0.15),       # plus ou moins de lumière
    layers.RandomContrast(0.15),         # plus ou moins de contraste
])

# 4. Modèle pré-entraîné sur ImageNet, gelé au départ
if NOM == "mobilenet":
    base = keras.applications.MobileNetV2(
        input_shape=(TAILLE, TAILLE, 3), include_top=False, weights="imagenet")
    pretraitement = keras.applications.mobilenet_v2.preprocess_input  # 0-255 -> -1..1
else:
    base = keras.applications.EfficientNetB0(
        input_shape=(TAILLE, TAILLE, 3), include_top=False, weights="imagenet")
    pretraitement = keras.applications.efficientnet.preprocess_input  # déjà inclus dans le modèle
base.trainable = False

entree = keras.Input(shape=(TAILLE, TAILLE, 3))
x = augmentation(entree)
x = pretraitement(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
sortie = layers.Dense(len(classes), activation="softmax")(x)
modele = keras.Model(entree, sortie)

# 5. Phase 1 : entraîner seulement la couche de sortie
modele.compile(optimizer=keras.optimizers.Adam(1e-3),
               loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h1 = modele.fit(train, epochs=EPOQUES_TETE, class_weight=poids)

# 6. Phase 2 (fine-tuning) : dégeler les 50 dernières couches, apprendre doucement
base.trainable = True
for couche in base.layers[:-COUCHES_DEGELEES]:
    couche.trainable = False
modele.compile(optimizer=keras.optimizers.Adam(1e-4),
               loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h2 = modele.fit(train, epochs=EPOQUES_FINE, class_weight=poids)

# 7. Sauvegarde du modèle et de l'ordre des classes
modele.save(f"modele_{NOM}.keras")
with open("classes.txt", "w") as f:
    f.write("\n".join(classes))

# 8. Courbe d'apprentissage
precision = h1.history["accuracy"] + h2.history["accuracy"]
plt.plot(precision, label="train")
plt.axvline(EPOQUES_TETE - 0.5, color="gray", linestyle="--", label="début du fine-tuning")
plt.xlabel("Époque")
plt.ylabel("Taux de bonnes réponses")
plt.title(f"Apprentissage {NOM}")
plt.legend()
plt.savefig(f"courbes_{NOM}.png")
print(f"Modèle sauvegardé dans modele_{NOM}.keras")
