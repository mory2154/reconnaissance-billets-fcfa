import sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tensorflow import keras
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

TAILLE = 224
ORDRE = ["500", "1000", "2000", "5000", "10000"]   # ordre d'affichage lisible

# Choix du modèle : python evaluer.py mobilenet   ou   python evaluer.py efficientnet
NOM = sys.argv[1] if len(sys.argv) > 1 else "efficientnet"

# 1. Charger le modèle et l'ordre des classes utilisé à l'entraînement
modele = keras.models.load_model(f"modele_{NOM}.keras")
classes = open("classes.txt").read().split("\n")

# 2. Charger les photos de test (jamais vues à l'entraînement), sans mélange
test = keras.utils.image_dataset_from_directory(
    "data/test", image_size=(TAILLE, TAILLE), batch_size=16, shuffle=False)

# 3. Prédire
probas = modele.predict(test)
vrais = np.concatenate([y for _, y in test])
predits = probas.argmax(axis=1)

vrais_noms = [classes[i] for i in vrais]
predits_noms = [classes[i] for i in predits]

# 4. Taux de bonnes réponses
print(f"Taux de bonnes réponses : {accuracy_score(vrais, predits):.1%}")

# 5. Matrice de confusion
ConfusionMatrixDisplay.from_predictions(vrais_noms, predits_noms, labels=ORDRE)
plt.xlabel("Prédit")
plt.ylabel("Vrai billet")
plt.title(f"Matrice de confusion {NOM} (photos de test)")
plt.savefig(f"matrice_confusion_{NOM}.png")
plt.close()

# 6. Liste des erreurs et planche d'images
erreurs = [i for i in range(len(vrais)) if vrais[i] != predits[i]]
print(f"\n{len(erreurs)} erreur(s) :")
for i in erreurs:
    print(f"  {test.file_paths[i]} : vrai {vrais_noms[i]} F, "
          f"prédit {predits_noms[i]} F (confiance {probas[i].max():.0%})")

if erreurs:
    n = min(len(erreurs), 9)
    plt.figure(figsize=(12, 12))
    for k, i in enumerate(erreurs[:n]):
        plt.subplot(3, 3, k + 1)
        plt.imshow(Image.open(test.file_paths[i]))
        plt.title(f"vrai {vrais_noms[i]} / prédit {predits_noms[i]}\n"
                  f"confiance {probas[i].max():.0%}")
        plt.axis("off")
    plt.savefig(f"erreurs_{NOM}.png")
