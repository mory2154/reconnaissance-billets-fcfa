import os

billets = ["500", "1000", "2000", "5000", "10000"]

for partie in ["train", "test"]:
    for billet in billets:
        os.makedirs(f"data/{partie}/{billet}", exist_ok=True)

print("Dossiers créés.")
