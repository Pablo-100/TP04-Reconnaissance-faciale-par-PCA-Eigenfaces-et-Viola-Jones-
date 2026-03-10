"""
TP04 - Programme principal
Reconnaissance faciale par PCA (Eigenfaces) et Viola-Jones

Structure attendue du dataset :
    dataset/
        person1/
            img1.jpg
            img2.jpg
        person2/
            img1.jpg
            ...

Usage :
    python main.py --dataset dataset --test test.jpg --threshold 3000
"""

import argparse
import cv2
import numpy as np
import os
from face_recognition_pca import FaceRecognitionPCA


# ─────────────────────────────────────────────
#  1. Reconnaissance simple
# ─────────────────────────────────────────────
def run_recognition(dataset_path, test_image_path, n_components=30, threshold=3000.0):
    """Exécute la reconnaissance sur une seule image test."""
    model = FaceRecognitionPCA(n_components=n_components)
    model.train(dataset_path)

    identity, dist, decision, annotated = model.recognize(test_image_path, threshold)

    print("\n" + "=" * 50)
    print("  RÉSULTAT DE LA RECONNAISSANCE")
    print("=" * 50)
    print(f"  Image test      : {test_image_path}")
    print(f"  Composantes (k) : {n_components}")
    print(f"  Seuil           : {threshold}")
    print(f"  Distance min    : {dist:.2f}" if dist else "  Distance min    : N/A")
    print(f"  Identité prédite: {identity}" if identity else "  Identité prédite: N/A")
    print(f"  Décision        : {decision}")
    print("=" * 50)

    cv2.imshow("Resultat", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────
#  2. Expérimentation : effet du nombre de composantes k
# ─────────────────────────────────────────────
def experiment_k(dataset_path, test_folder, threshold=3000.0):
    """Compare k = 10, 20, 50 composantes sur toutes les images test."""
    k_values = [10, 20, 50]

    print("\n" + "=" * 60)
    print("  EXPÉRIENCE : Effet du nombre de composantes k")
    print("=" * 60)

    for k in k_values:
        model = FaceRecognitionPCA(n_components=k)
        model.train(dataset_path)

        correct = 0
        total = 0

        for person_name in sorted(os.listdir(test_folder)):
            person_dir = os.path.join(test_folder, person_name)
            if not os.path.isdir(person_dir):
                continue
            for img_name in os.listdir(person_dir):
                img_path = os.path.join(person_dir, img_name)
                identity, dist, decision, _ = model.recognize(img_path, threshold)
                if identity is None:
                    continue
                total += 1
                if identity == person_name and decision == "Match":
                    correct += 1

        rate = (correct / total * 100) if total > 0 else 0
        print(f"  k = {k:3d}  |  Reconnaissance : {correct}/{total}  |  Taux : {rate:.1f}%")

    print("=" * 60)


# ─────────────────────────────────────────────
#  3. Expérimentation : effet du seuil + métriques
# ─────────────────────────────────────────────
def experiment_threshold(dataset_path, test_folder, n_components=30):
    """
    Étudie l'effet du seuil sur :
    - Taux de reconnaissance
    - Faux rejets (FR) : personne connue rejetée
    - Fausses acceptations (FA) : personne inconnue acceptée
    """
    model = FaceRecognitionPCA(n_components=n_components)
    model.train(dataset_path)

    # Récupérer les identités connues (celles du dataset d'entraînement)
    known_identities = set(model.labels)

    # Collecter les résultats pour chaque image test
    results = []
    for person_name in sorted(os.listdir(test_folder)):
        person_dir = os.path.join(test_folder, person_name)
        if not os.path.isdir(person_dir):
            continue
        for img_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_name)
            identity, dist, _, _ = model.recognize(img_path, threshold=float("inf"))
            if dist is None:
                continue
            is_known = person_name in known_identities
            results.append({
                "true_label": person_name,
                "predicted": identity,
                "distance": dist,
                "is_known": is_known,
            })

    thresholds = [1000, 2000, 3000, 4000, 5000, 6000, 8000, 10000]

    print("\n" + "=" * 80)
    print("  EXPÉRIENCE : Effet du seuil (Distance vs Décision)")
    print("=" * 80)
    print(f"  {'Seuil':>8}  |  {'Taux Reco':>10}  |  {'Faux Rejets':>12}  |  {'Fausses Accept':>15}")
    print("-" * 80)

    for thr in thresholds:
        correct = 0
        total_known = 0
        false_reject = 0
        false_accept = 0

        for r in results:
            if r["is_known"]:
                total_known += 1
                if r["distance"] < thr and r["predicted"] == r["true_label"]:
                    correct += 1
                elif r["distance"] >= thr:
                    false_reject += 1
            else:
                # Personne inconnue
                if r["distance"] < thr:
                    false_accept += 1

        rate = (correct / total_known * 100) if total_known > 0 else 0
        print(f"  {thr:>8}  |  {rate:>9.1f}%  |  {false_reject:>12}  |  {false_accept:>15}")

    print("=" * 80)


# ─────────────────────────────────────────────
#  4. Affichage des Eigenfaces
# ─────────────────────────────────────────────
def show_eigenfaces(dataset_path, n_components=10):
    """Affiche les premières eigenfaces."""
    model = FaceRecognitionPCA(n_components=n_components)
    X, y = model.load_dataset(dataset_path)
    model.compute_pca(X)

    # Affichage du visage moyen
    mean_face = model.mean.reshape(100, 100)
    mean_display = cv2.normalize(mean_face, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Affichage des eigenfaces
    n_show = min(n_components, 10)
    row_height = 100
    total_width = (n_show + 1) * 100
    canvas = np.zeros((row_height, total_width), dtype=np.uint8)

    canvas[:, :100] = mean_display
    for i in range(n_show):
        ef = model.eigenvectors[:, i].reshape(100, 100)
        ef_display = cv2.normalize(ef, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        canvas[:, (i + 1) * 100 : (i + 2) * 100] = ef_display

    cv2.imshow("Visage moyen + Eigenfaces", canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TP04 - Reconnaissance faciale PCA + Viola-Jones")
    parser.add_argument("--dataset", type=str, default="dataset", help="Chemin du dossier d'entraînement")
    parser.add_argument("--test", type=str, default=None, help="Chemin d'une image test unique")
    parser.add_argument("--test_folder", type=str, default=None, help="Dossier de test (même structure que dataset)")
    parser.add_argument("--k", type=int, default=30, help="Nombre de composantes principales")
    parser.add_argument("--threshold", type=float, default=3000.0, help="Seuil de décision")
    parser.add_argument("--mode", type=str, default="recognize",
                        choices=["recognize", "exp_k", "exp_threshold", "eigenfaces"],
                        help="Mode d'exécution")
    args = parser.parse_args()

    if args.mode == "recognize":
        if args.test is None:
            print("Erreur : spécifiez --test <chemin_image>")
        else:
            run_recognition(args.dataset, args.test, args.k, args.threshold)

    elif args.mode == "exp_k":
        folder = args.test_folder or args.dataset
        experiment_k(args.dataset, folder, args.threshold)

    elif args.mode == "exp_threshold":
        folder = args.test_folder or args.dataset
        experiment_threshold(args.dataset, folder, args.k)

    elif args.mode == "eigenfaces":
        show_eigenfaces(args.dataset, args.k)
