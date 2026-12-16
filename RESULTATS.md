# Résultats

## En résumé

| | EfficientNetB0 (retenu) | MobileNetV2 |
|---|---|---|
| **Validation croisée en 5 plis (photos d'entraînement)** | **84,9 % ± 3,3 %** | 77,3 % ± 5,8 % |
| **Test (50 photos, évaluation finale)** | **88 %** (44/50) | 88 % (44/50) |
| Erreur la plus confiante sur le test | 99 % | 89 % |
| Taille des poids pré-entraînés | ~16 Mo | ~9 Mo |

La démarche suit trois temps : on **choisit** le modèle par validation croisée sur les photos d'entraînement, on l'**entraîne** sur toutes ces photos, puis on l'**évalue** une fois sur les photos de test.

---

## 1. Les données

| Billet | Photos prises | Écartées (noires) | Entraînement | Test |
|---|---|---|---|---|
| 500 F | 32 | 2 | 20 | 10 |
| 1 000 F | 34 | 0 | 24 | 10 |
| 2 000 F | 36 | 0 | 26 | 10 |
| 5 000 F | 37 | 2 | 25 | 10 |
| 10 000 F | 34 | 0 | 24 | 10 |
| **Total** | **173** | **4** | **119** | **50** |

- **Conditions de prise de vue :** recto et verso. Pour la lumière : jour, lampe, faible lumière et contre-jour. Pour les fonds : table en bois, pagne, carrelage, serviette, feuille blanche, cahier, bac en plastique et billet tenu en main.
- **Photos écartées :** 4 photos prises lumière éteinte, où l'on ne voit pas le billet. Elles sont écartées automatiquement si leur luminosité moyenne est inférieure à 20 sur 255.
- **Répartition :** les photos de chaque billet sont mélangées avec une graine fixe (42), et les 10 premières vont dans le test. La répartition est donc reproductible.
- **Taille :** les photos sont réduites à 640 px au maximum pour alléger le dépôt.

## 2. Pourquoi un modèle pré-entraîné

Nous avons 20 à 26 photos d'entraînement par billet. C'est trop peu pour qu'un réseau construit soi-même apprenne seul à reconnaître des formes. Un modèle pré-entraîné sur ImageNet (1,4 million d'images) sait déjà détecter des contours, des couleurs et des textures. Il ne reste qu'à lui apprendre à distinguer nos 5 billets.

Ce choix correspond à ce qu'on trouve dans la littérature sur la reconnaissance de billets :
- Dans une étude sur les billets bangladais comparant ResNet152v2, MobileNet et NASNetMobile, MobileNet a obtenu le meilleur score sur le plus grand jeu de données, 8 000 images ([arXiv:2101.05081](https://arxiv.org/abs/2101.05081)).
- BankNote-Net, le modèle de reconnaissance de billets de Microsoft destiné aux personnes malvoyantes, repose sur MobileNetV2 parce qu'il doit tourner sur mobile ([arXiv:2204.03738](https://arxiv.org/abs/2204.03738)).
- Pour les billets FCFA, Diarra et al. (JRI 2022) ont détecté les faux billets de 10 000 F avec AlexNet, en s'appuyant sur plus de 4 000 photos prises au smartphone ([DOI 10.4108/eai.24-11-2022.2329802](https://eudl.eu/doi/10.4108/eai.24-11-2022.2329802)).

Nous avons comparé deux modèles légers, adaptés à une application mobile : **MobileNetV2** et **EfficientNetB0**.

## 3. L'entraînement (identique pour tous les modèles)

| Paramètre | Valeur |
|---|---|
| Taille d'entrée | 224 × 224 |
| Augmentation (entraînement seulement) | rotation ±180°, zoom 15 %, luminosité 15 %, contraste 15 % |
| Phase 1 | modèle gelé, seule la couche de sortie apprend : 15 époques, Adam, taux d'apprentissage 1e-3 |
| Phase 2 (fine-tuning) | dernières couches dégelées : 20 époques, Adam (couches et taux d'apprentissage choisis par validation croisée) |
| Régularisation | Dropout 0,3 |
| Déséquilibre des classes | poids par classe (le 500 F a moins de photos) |

**Pourquoi une rotation jusqu'à ±180° ?** Sur nos photos, et devant le jury, le billet peut être en paysage, en portrait ou à l'envers. Nous n'avons pas utilisé de retournement miroir, car un billet en miroir n'existe pas dans la réalité.

## 4. Choix du modèle par validation croisée

**Méthode :** les 119 photos d'entraînement sont découpées en 5 plis stratifiés, chacun contenant la même proportion de chaque billet. Pour chaque configuration, on entraîne 5 fois : à chaque fois, le modèle apprend sur 4 plis (environ 95 photos) et il est validé sur le 5e (environ 24 photos). Chaque photo sert donc exactement une fois à la validation. **Les photos de test ne sont jamais utilisées à cette étape.** Le script est `validation_croisee.py`.

| Configuration | Pli 1 | Pli 2 | Pli 3 | Pli 4 | Pli 5 | **Moyenne ± écart-type** |
|---|---|---|---|---|---|---|
| MobileNetV2, 30 couches, taux 1e-5 | 58,3 % | 45,8 % | 50,0 % | 54,2 % | 60,9 % | 53,8 % ± 5,5 % |
| MobileNetV2, 50 couches, taux 1e-4 | 75,0 % | 70,8 % | 79,2 % | 87,5 % | 73,9 % | 77,3 % ± 5,8 % |
| **EfficientNetB0, 50 couches, taux 1e-4** | **87,5 %** | **83,3 %** | **79,2 %** | **87,5 %** | **87,0 %** | **84,9 % ± 3,3 %** |

![Validation croisée](validation_croisee.png)

**Ce qu'on en conclut :**
1. **Il faut dégeler plus de couches, avec un taux d'apprentissage plus élevé.** On passe de 53,8 % à 77,3 % avec MobileNetV2. Avec 30 couches et un taux de 1e-5, le modèle ne s'adapte pas assez aux billets.
2. **EfficientNetB0 est meilleur que MobileNetV2.** Il gagne 7,6 points en moyenne, et il n'est **jamais moins bon** sur aucun des 5 plis : il est meilleur sur 3 plis et à égalité sur les 2 autres. Il est aussi **plus stable**, avec un écart-type de 3,3 points contre 5,8.

**EfficientNetB0 est donc retenu.** Il est un peu plus lourd que MobileNetV2 (environ 16 Mo de poids contre 9 Mo), mais il reste léger et adapté à un téléphone.

## 5. Entraînement final et courbes d'apprentissage

Le modèle retenu est ensuite entraîné sur les 119 photos d'entraînement (`python entrainer.py efficientnet`).

| EfficientNetB0 (retenu) | MobileNetV2 (comparaison) |
|---|---|
| ![Courbes EfficientNetB0](courbes_efficientnet.png) | ![Courbes MobileNetV2](courbes_mobilenet.png) |

La ligne en pointillés marque le début du fine-tuning.

## 6. Évaluation finale sur les 50 photos de test

| EfficientNetB0 (88 %) | MobileNetV2 (88 %) |
|---|---|
| ![Matrice EfficientNetB0](matrice_confusion_efficientnet.png) | ![Matrice MobileNetV2](matrice_confusion_mobilenet.png) |

| Billet | EfficientNetB0 | MobileNetV2 |
|---|---|---|
| 500 F | 8/10 | 10/10 |
| 1 000 F | 9/10 | 8/10 |
| 2 000 F | 8/10 | 7/10 |
| 5 000 F | 9/10 | 10/10 |
| 10 000 F | 10/10 | 9/10 |

**Sur le test, les deux modèles sont à égalité (88 %).** Avec 50 photos, une photo vaut 2 points : le test ne permet donc pas de les départager. La validation croisée, qui repose sur 119 validations, donne une estimation plus fiable, et c'est elle qui fonde le choix.

Les deux modèles ne se trompent pas sur les mêmes photos. Leurs erreurs viennent donc de conditions de prise de vue difficiles, plutôt que d'un billet impossible à reconnaître.

## 7. Trois erreurs expliquées (EfficientNetB0)

![Erreurs EfficientNetB0](erreurs_efficientnet.png)

**Erreur 1 : un 5 000 F prédit comme 10 000 F (confiance 99 %), billet posé dans un bac en plastique bleu.**
Le fond bleu vif donne une teinte bleue à toute la photo. Le vert du 5 000 F tire alors vers le bleu-violet du 10 000 F. Le modèle se trompe en étant presque certain de sa réponse : le fond peut fortement fausser la décision, et le seuil ne peut rien contre une erreur aussi confiante. Il faudrait plus de photos sur des fonds colorés à l'entraînement, ou recadrer la photo sur le billet.

**Erreur 2 : un 2 000 F prédit comme 5 000 F (confiance 85 %), billet usé posé sur du carrelage orange.**
La lumière chaude et le carrelage orange-brun changent les couleurs du billet : son bleu tire vers le vert-gris du 5 000 F. Le billet est aussi froissé et usé. On retrouve le même problème que dans l'erreur 1 : l'environnement modifie la couleur perçue.

**Erreur 3 : un 500 F prédit comme 2 000 F (confiance 43 %), billet usé posé sur une table en bois foncé.**
Le billet est délavé, et ses couleurs se confondent avec les tons du bois. Le modèle hésite, et sa confiance est faible : `predire.py` répond donc **« Reprends la photo »** au lieu d'une mauvaise valeur. C'est exactement le rôle du seuil.

## 8. Le seuil de « Reprends la photo »

Le seuil est fixé à **70 %**. Sur les 6 erreurs d'EfficientNetB0 sur le test :
- **3 sont rattrapées** (confiances de 43 %, 61 % et 64 %) : le programme demande de reprendre la photo ;
- **3 passent quand même** (82 %, 85 % et 99 %) : le modèle se trompe en étant sûr de lui.

Le seuil réduit les mauvaises réponses, mais il ne les supprime pas.

## 9. Limites (en toute honnêteté)

- **Petit jeu de données.** Avec 119 photos d'entraînement et 50 de test, les scores restent des estimations imprécises, comme le montrent les écarts-types de la validation croisée.
- **Le test avait déjà été consulté.** Lors des premiers essais, avant la mise en place de la validation croisée, nous avions comparé quelques réglages en regardant le score sur le test. La validation croisée a ensuite confirmé ces réglages et choisi le modèle sans utiliser le test, mais le score de 88 % reste peut-être légèrement optimiste.
- **Un seul exemplaire par billet.** Toutes les photos d'un même billet montrent probablement le même exemplaire. Un billet plus neuf ou plus usé que ceux qu'on a photographiés pourrait être moins bien reconnu.
- **Des erreurs confiantes.** Une erreur sur le test atteint 99 % de confiance, et le seuil ne protège pas contre ce type d'erreur.

## 10. Pistes d'amélioration

1. Prendre plus de photos, avec **plusieurs exemplaires de chaque billet** (neufs et usés) et **plus de fonds colorés**.
2. **Recadrer la photo sur le billet** avant de la classer, pour réduire l'influence du fond (voir les erreurs 1 et 2).
3. Tester d'autres réglages par validation croisée, par exemple le nombre de couches dégelées ou l'intensité de l'augmentation.
4. Ajouter une classe **« pas un billet »**, pour répondre correctement quand la photo ne montre aucun billet.
