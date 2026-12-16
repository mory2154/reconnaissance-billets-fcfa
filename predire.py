import sys
import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras

TAILLE = 224       # taille d'entrée du modèle
SEUIL = 0.70       # en dessous de 70 % de confiance, on demande de reprendre la photo

# Charger le modèle retenu et l'ordre des classes (une seule fois)
modele = keras.models.load_model("modele_efficientnet.keras")
classes = open("classes.txt").read().split("\n")


def predire(image):
    """Reçoit une image PIL, renvoie (texte de la réponse, probabilités par billet)."""
    # Préparer la photo exactement comme les photos d'entraînement
    image = ImageOps.exif_transpose(image).convert("RGB")   # remet la photo droite
    image.thumbnail((640, 640))                             # même réduction que preparer_donnees.py
    image = image.resize((TAILLE, TAILLE))                  # taille attendue par le modèle
    x = np.array(image, dtype="float32")[np.newaxis]        # forme (1, 224, 224, 3)

    # Prédire
    probas = modele.predict(x, verbose=0)[0]
    meilleur = probas.argmax()
    confiance = probas[meilleur]

    # Répondre
    if confiance >= SEUIL:
        valeur = int(classes[meilleur])
        texte = f"Billet de {valeur:,} F".replace(",", " ") + f"  (confiance {confiance:.0%})"
    else:
        texte = f"Reprends la photo  (confiance trop faible : {confiance:.0%})"

    probabilites = {f"{int(c):,} F".replace(",", " "): float(p) for c, p in zip(classes, probas)}
    return texte, probabilites


# Utilisation en ligne de commande : python predire.py photo.jpg
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Utilisation : python predire.py photo.jpg")
        sys.exit(1)
    texte, _ = predire(Image.open(sys.argv[1]))
    print(texte)
