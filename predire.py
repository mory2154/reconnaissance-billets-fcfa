import sys
import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras

TAILLE = 224       # taille d'entrée du modèle
SEUIL = 0.70       # en dessous de 70 % de confiance, on demande de reprendre la photo

# 1. Vérifier qu'on a bien donné une photo : python predire.py photo.jpg
if len(sys.argv) != 2:
    print("Utilisation : python predire.py photo.jpg")
    sys.exit(1)

# 2. Charger le modèle choisi et l'ordre des classes
modele = keras.models.load_model("modele_efficientnet.keras")
classes = open("classes.txt").read().split("\n")

# 3. Préparer la photo exactement comme les photos d'entraînement
image = Image.open(sys.argv[1])
image = ImageOps.exif_transpose(image).convert("RGB")   # remet la photo droite
image.thumbnail((640, 640))                             # même réduction que preparer_donnees.py
image = image.resize((TAILLE, TAILLE))                  # taille attendue par le modèle
x = np.array(image, dtype="float32")[np.newaxis]        # forme (1, 224, 224, 3)

# 4. Prédire
probas = modele.predict(x, verbose=0)[0]
meilleur = probas.argmax()
confiance = probas[meilleur]

# 5. Répondre
if confiance >= SEUIL:
    valeur = int(classes[meilleur])
    print(f"Billet de {valeur:,} F".replace(",", " ") + f"  (confiance {confiance:.0%})")
else:
    print(f"Reprends la photo  (confiance trop faible : {confiance:.0%})")
