# TP04 — Questions d'Analyse

## 1. Pourquoi PCA nécessite un bon alignement des visages ?

PCA calcule une **base de vecteurs propres (eigenfaces)** à partir de la covariance pixel-à-pixel
de tous les visages d'entraînement. Chaque pixel à la position (i, j) doit correspondre à la
**même région anatomique** (œil gauche, nez, bouche…) sur toutes les images.

Si les visages sont mal alignés (décalés, tournés, de tailles différentes), un même pixel
correspondra à des structures différentes d'une image à l'autre. La covariance captée sera
du **bruit de position** plutôt que de la vraie variabilité faciale. Les eigenfaces deviennent
alors non interprétables et la projection perd son pouvoir discriminant.

C'est pourquoi la détection Viola-Jones + le redimensionnement à 100×100 sont essentiels :
ils normalisent la position et l'échelle de chaque visage avant la PCA.

---

## 2. Que se passe-t-il si k est trop faible ?

Avec peu de composantes (ex. k = 5-10), on ne conserve que les **directions de variance
maximale** — généralement l'illumination globale et les grandes formes.

- Les **détails fins** (texture de peau, contour des yeux, forme du nez) sont perdus.
- Des personnes différentes mais ayant une forme de visage similaire seront **confondues**.
- Le **taux de reconnaissance chute**, et les **fausses acceptations augmentent** car
  les projections de personnes différentes se retrouvent proches.

→ Sous-apprentissage (underfitting) : le modèle n'a pas assez d'information pour discriminer.

---

## 3. Que se passe-t-il si k est trop élevé ?

Avec trop de composantes (ex. k ≈ N ou k → D) :

- On inclut des **composantes à faible variance**, qui capturent essentiellement du **bruit**
  (bruit du capteur, micro-variations d'illumination, artefacts de compression).
- La distance Euclidienne dans cet espace étendu est **polluée par le bruit** :
  deux images de la même personne peuvent avoir une grande distance sur ces axes bruiteux.
- Le **taux de faux rejets augmente**.
- Le temps de calcul augmente inutilement.

→ Sur-apprentissage (overfitting) au bruit. En pratique, k = 20 à 50 est un bon compromis
  pour des bases de quelques centaines d'images.

---

## 4. Pourquoi la distance Euclidienne est adaptée dans l'espace PCA ?

Dans l'espace original (10 000 dimensions pour 100×100), la distance Euclidienne souffre
de la **malédiction de la dimensionnalité** : toutes les distances deviennent similaires
et non discriminantes.

PCA projette les données dans un **sous-espace de dimension réduite** (k dimensions)
où les axes sont :
- **Orthogonaux** (décorrélés)
- **Ordonnés par variance décroissante**
- Les dimensions non informatives sont éliminées

Dans ce sous-espace compact, la distance Euclidienne retrouve sa **signification géométrique** :
deux points proches représentent réellement des visages similaires. De plus, si les données
suivent approximativement une distribution gaussienne (hypothèse raisonnable après centrage),
la distance Euclidienne dans l'espace PCA est liée à la **vraisemblance** de l'observation.

---

## 5. Quelles sont les limites d'Eigenfaces face aux variations d'illumination ?

C'est la **principale faiblesse** d'Eigenfaces :

1. **La variance d'illumination domine** : les premières composantes principales captent
   souvent la direction de l'éclairage plutôt que l'identité. Deux images de la même personne
   sous des éclairages différents peuvent être plus éloignées que deux personnes différentes
   sous le même éclairage.

2. **PCA est linéaire** : elle ne peut pas modéliser les effets non-linéaires des ombres
   et de la réflexion spéculaire.

3. **Pas d'invariance intégrée** : contrairement aux méthodes comme LBP (Local Binary Patterns)
   ou Fisherfaces (LDA), PCA ne cherche pas explicitement à séparer les classes.

**Solutions possibles :**
- Pré-traitement : égalisation d'histogramme, normalisation d'illumination
- Fisherfaces (LDA) : maximise le ratio inter-classe / intra-classe
- LBPH : descripteurs locaux robustes à l'illumination
- Deep Learning : réseaux CNN appris sur des millions de visages avec data augmentation
