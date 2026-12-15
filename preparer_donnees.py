import os
import random
from PIL import Image, ImageOps, ImageStat

BILLETS = ["500", "1000", "2000", "5000", "10000"]
NB_TEST = 10          # photos gardées pour le test, par billet (énoncé)
TAILLE_MAX = 640      # taille max en pixels (allège le dépôt)
SEUIL_NOIR = 20       # luminosité moyenne (0-255) en dessous de laquelle la photo est rejetée

random.seed(42)       # même mélange à chaque exécution (reproductible)

for billet in BILLETS:
    for partie in ["train", "test"]:
        for ancien in os.listdir(f"data/{partie}/{billet}"):
            if ancien.endswith(".jpg"):
                os.remove(f"data/{partie}/{billet}/{ancien}")
    dossier = f"data/brut/{billet}"
    photos = sorted(f for f in os.listdir(dossier)
                    if f.lower().endswith((".jpg", ".jpeg", ".png")))

    # 1. Charger les photos et écarter celles qui sont quasi noires
    images, rejetees = [], []
    for nom in photos:
        image = Image.open(os.path.join(dossier, nom))
        image = ImageOps.exif_transpose(image).convert("RGB")
        if ImageStat.Stat(image.convert("L")).mean[0] < SEUIL_NOIR:
            rejetees.append(nom)
        else:
            images.append(image)

    # 2. Mélanger puis répartir : 10 en test, le reste en train
    random.shuffle(images)
    for i, image in enumerate(images):
        partie = "test" if i < NB_TEST else "train"
        image.thumbnail((TAILLE_MAX, TAILLE_MAX))
        image.save(f"data/{partie}/{billet}/{billet}_{i:02d}.jpg", quality=90)

    print(f"{billet} F : {len(images) - NB_TEST} train, {NB_TEST} test, "
          f"{len(rejetees)} rejetée(s) {rejetees if rejetees else ''}")
