# TP04 — Reconnaissance faciale par PCA (Eigenfaces) et Viola-Jones

## Objectifs

- Détection de visage par la méthode de **Viola-Jones** (Cascades de Haar)
- Construction d'un modèle de reconnaissance par **ACP** (PCA – Eigenfaces)
- Projection des visages dans un sous-espace de dimension réduite
- Comparaison des vecteurs par **distance Euclidienne**
- Prise de décision par **seuillage** de distance

## Structure du projet

```
tp4/
├── face_recognition_pca.py   # Classe FaceRecognitionPCA
├── main.py                   # Programme principal + expérimentations
├── analyse.md                # Réponses aux questions d'analyse
├── README.md
├── dataset/                  # Images d'entraînement
│   ├── cr7/
│   │   ├── image1.png
│   │   ├── image2.png
│   │   └── ...
│   └── messi/
│       ├── image1.png
│       └── ...
└── image.png                 # Image test
```

## Prérequis

```bash
pip install opencv-python numpy
```

## Utilisation

### 1. Reconnaissance d'une image test

```bash
python main.py --dataset dataset --test image.png --k 5 --threshold 3000
```

**Résultat :**
```
  Distance min    : 2303.96
  Identité prédite: cr7
  Décision        : Match
```

### 2. Comparer l'effet du nombre de composantes (k = 10, 20, 50)

```bash
python main.py --mode exp_k --dataset dataset --test_folder test_images --threshold 3000
```

### 3. Étudier l'effet du seuil (faux rejets / fausses acceptations)

```bash
python main.py --mode exp_threshold --dataset dataset --test_folder test_images --k 5
```

### 4. Afficher le visage moyen + Eigenfaces

```bash
python main.py --mode eigenfaces --dataset dataset --k 10
```

## Classe `FaceRecognitionPCA`

| Méthode | Description |
|---|---|
| `__init__(n_components)` | Initialise le détecteur Viola-Jones et le nombre de composantes PCA |
| `detect_face(image)` | Détecte et extrait le visage redimensionné à 100×100 |
| `load_dataset(path)` | Charge les images du dataset structuré par personne |
| `compute_pca(X)` | Calcule moyenne, centrage, covariance, vecteurs propres |
| `project(face_vector)` | Projette un visage dans l'espace PCA réduit |
| `train(dataset_path)` | Pipeline complet : chargement → PCA → projection |
| `recognize(image_path, threshold)` | Retourne identité, distance, décision (Match/No Match) |

## Préparation du dataset

Structurer les images en sous-dossiers par personne :

```
dataset/
    personne1/
        photo1.jpg
        photo2.jpg
        ...
    personne2/
        photo1.jpg
        ...
```

- **5+ photos minimum** par personne
- Visage **de face** (requis par Viola-Jones)
- Formats acceptés : `.jpg`, `.png`, `.bmp`

## Résultats obtenus

| Personne | Distance min | Distance moyenne |
|---|---|---|
| cr7 | 2304.0 | 4979.8 |
| messi | 3670.9 | 6299.6 |

**Image test** (`image.png` = cr7) → correctement identifié comme **cr7** avec distance 2304.

## Questions d'analyse

Voir [analyse.md](analyse.md) pour les réponses détaillées :

1. Pourquoi PCA nécessite un bon alignement des visages ?
2. Que se passe-t-il si k est trop faible / trop élevé ?
3. Pourquoi la distance Euclidienne est adaptée dans l'espace PCA ?
4. Limites d'Eigenfaces face aux variations d'illumination

## Auteur

TP réalisé dans le cadre du module **Biométrie & Traitement d'images** — ING-4 S2 SSIR
