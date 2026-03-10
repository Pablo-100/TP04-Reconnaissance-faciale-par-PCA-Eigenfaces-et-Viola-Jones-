"""
Script utilitaire pour créer un dataset de démonstration.
Génère des visages synthétiques simples (dessins) pour tester le pipeline.
Pour un vrai TP, remplacez par de vraies photos structurées dans dataset/.
"""
import cv2
import numpy as np
import os


def draw_synthetic_face(seed, name, size=200):
    """Dessine un visage schématique avec des variations basées sur le seed."""
    rng = np.random.RandomState(seed)
    img = np.ones((size, size, 3), dtype=np.uint8) * 200  # fond gris clair

    cx, cy = size // 2, size // 2

    # Forme du visage (ellipse)
    face_w = 60 + rng.randint(-5, 10)
    face_h = 75 + rng.randint(-5, 10)
    skin_color = (180 + rng.randint(-20, 20), 160 + rng.randint(-20, 20), 140 + rng.randint(-20, 20))
    cv2.ellipse(img, (cx, cy), (face_w, face_h), 0, 0, 360, skin_color, -1)
    cv2.ellipse(img, (cx, cy), (face_w, face_h), 0, 0, 360, (100, 80, 60), 2)

    # Yeux
    eye_y = cy - 15 + rng.randint(-3, 3)
    eye_dist = 20 + rng.randint(-3, 5)
    eye_size = 6 + rng.randint(-1, 2)
    cv2.circle(img, (cx - eye_dist, eye_y), eye_size, (50, 40, 30), -1)
    cv2.circle(img, (cx + eye_dist, eye_y), eye_size, (50, 40, 30), -1)
    # Pupilles
    cv2.circle(img, (cx - eye_dist, eye_y), eye_size // 2, (10, 10, 10), -1)
    cv2.circle(img, (cx + eye_dist, eye_y), eye_size // 2, (10, 10, 10), -1)

    # Nez
    nose_len = 12 + rng.randint(-2, 4)
    cv2.line(img, (cx, cy - 5), (cx, cy + nose_len), (120, 100, 80), 2)

    # Bouche
    mouth_y = cy + 30 + rng.randint(-3, 5)
    mouth_w = 18 + rng.randint(-3, 5)
    cv2.ellipse(img, (cx, mouth_y), (mouth_w, 5), 0, 0, 180, (80, 50, 50), 2)

    # Sourcils
    brow_y = eye_y - 12
    brow_angle = rng.randint(-5, 5)
    cv2.line(img, (cx - eye_dist - 8, brow_y + brow_angle), (cx - eye_dist + 8, brow_y - brow_angle), (70, 50, 30), 2)
    cv2.line(img, (cx + eye_dist - 8, brow_y - brow_angle), (cx + eye_dist + 8, brow_y + brow_angle), (70, 50, 30), 2)

    return img


def create_demo_dataset(base_path="dataset", n_persons=5, n_images=6):
    """Crée un dataset avec n_persons personnes et n_images par personne."""
    os.makedirs(base_path, exist_ok=True)
    
    names = ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace"][:n_persons]
    
    for i, name in enumerate(names):
        person_dir = os.path.join(base_path, name)
        os.makedirs(person_dir, exist_ok=True)
        for j in range(n_images):
            seed = i * 1000 + j
            img = draw_synthetic_face(seed, name)
            path = os.path.join(person_dir, f"{j+1:02d}.jpg")
            cv2.imwrite(path, img)
    
    print(f"[OK] Dataset créé dans '{base_path}/' : {n_persons} personnes x {n_images} images")
    return names


def create_test_image(dataset_path="dataset", output_path="photo.jpg"):
    """Crée une image test en prenant un visage d'une personne existante (variante)."""
    # Générer une variante de la première personne
    img = draw_synthetic_face(seed=42, name="test")
    cv2.imwrite(output_path, img)
    print(f"[OK] Image test créée : '{output_path}'")


if __name__ == "__main__":
    names = create_demo_dataset("dataset", n_persons=5, n_images=6)
    create_test_image("dataset", "photo.jpg")
    
    # Créer aussi un dossier test_images avec une structure similaire
    os.makedirs("test_images", exist_ok=True)
    for i, name in enumerate(names):
        person_dir = os.path.join("test_images", name)
        os.makedirs(person_dir, exist_ok=True)
        # 2 images test par personne (seeds différents)
        for j in range(2):
            seed = i * 1000 + 100 + j
            img = draw_synthetic_face(seed, name)
            path = os.path.join(person_dir, f"test_{j+1:02d}.jpg")
            cv2.imwrite(path, img)
    
    print(f"[OK] Dossier test_images/ créé")
    print("\nVous pouvez maintenant lancer :")
    print('  python main.py --dataset dataset --test photo.jpg --k 30 --threshold 3000')
