import cv2
import numpy as np
import os


class FaceRecognitionPCA:

    def __init__(self, n_components=30):
        """
        Initialise :
        - détecteur Viola-Jones (cascade de Haar)
        - nombre de composantes principales
        - variables internes (mean, eigenvectors, projections, labels)
        """
        self.n_components = n_components
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.mean = None
        self.eigenvectors = None
        self.projections = None
        self.labels = None

    def detect_face(self, image):
        """
        Entrée : image (BGR)
        Sortie : visage détecté en niveaux de gris (100x100), ou None
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        if len(faces) == 0:
            # Fallback : utiliser l'image entière (utile pour images pré-découpées)
            return cv2.resize(gray, (100, 100))
        # Sélection du plus grand visage (par surface)
        largest = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = largest
        face_roi = gray[y : y + h, x : x + w]
        face_resized = cv2.resize(face_roi, (100, 100))
        return face_resized

    def detect_face_with_rect(self, image):
        """
        Comme detect_face mais retourne aussi les coordonnées du rectangle.
        Retourne (face_100x100, (x, y, w, h)) ou (None, None)
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        if len(faces) == 0:
            # Fallback : utiliser l'image entière
            h_img, w_img = gray.shape[:2]
            face_resized = cv2.resize(gray, (100, 100))
            return face_resized, (0, 0, w_img, h_img)
        largest = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = largest
        face_roi = gray[y : y + h, x : x + w]
        face_resized = cv2.resize(face_roi, (100, 100))
        return face_resized, (x, y, w, h)

    def load_dataset(self, dataset_path):
        """
        Parcourt un dossier structuré par personne :
            dataset/
                person1/
                    img1.jpg
                    img2.jpg
                person2/
                    ...
        Retourne X (N x 10000), y (labels)
        """
        X = []
        y = []
        for person_name in sorted(os.listdir(dataset_path)):
            person_dir = os.path.join(dataset_path, person_name)
            if not os.path.isdir(person_dir):
                continue
            for img_name in os.listdir(person_dir):
                img_path = os.path.join(person_dir, img_name)
                image = cv2.imread(img_path)
                if image is None:
                    continue
                face = self.detect_face(image)
                if face is None:
                    print(f"[WARN] Aucun visage détecté dans {img_path}")
                    continue
                X.append(face.flatten().astype(np.float64))
                y.append(person_name)
        X = np.array(X)
        y = np.array(y)
        print(f"[INFO] Dataset chargé : {X.shape[0]} images, {len(set(y))} personnes")
        return X, y

    def compute_pca(self, X):
        """
        Calcul PCA :
        - moyenne
        - centrage
        - covariance (astuce : utiliser X X^T si N < D)
        - valeurs/vecteurs propres
        - tri décroissant
        - sélection des n_components premiers
        """
        N, D = X.shape
        # Moyenne
        self.mean = np.mean(X, axis=0)
        # Centrage
        X_centered = X - self.mean

        # Astuce PCA : si N < D, calculer la covariance N×N au lieu de D×D
        if N < D:
            C_small = X_centered @ X_centered.T / (N - 1)  # (N x N)
            eigenvalues, eigenvectors_small = np.linalg.eigh(C_small)
            # Tri décroissant
            idx = np.argsort(eigenvalues)[::-1]
            eigenvalues = eigenvalues[idx]
            eigenvectors_small = eigenvectors_small[:, idx]
            # Projection dans l'espace original D
            eigenvectors = X_centered.T @ eigenvectors_small  # (D x N)
            # Normalisation
            for i in range(eigenvectors.shape[1]):
                norm = np.linalg.norm(eigenvectors[:, i])
                if norm > 0:
                    eigenvectors[:, i] /= norm
        else:
            C = X_centered.T @ X_centered / (N - 1)  # (D x D)
            eigenvalues, eigenvectors = np.linalg.eigh(C)
            idx = np.argsort(eigenvalues)[::-1]
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:, idx]

        # Sélection des k premières composantes
        k = min(self.n_components, len(eigenvalues))
        self.eigenvectors = eigenvectors[:, :k]  # (D x k)
        self.eigenvalues = eigenvalues[:k]

        print(f"[INFO] PCA calculée : {k} composantes retenues")
        print(f"[INFO] Variance expliquée : {np.sum(self.eigenvalues) / np.sum(np.abs(eigenvalues)) * 100:.1f}%")

    def project(self, face_vector):
        """
        Projection d'un vecteur visage dans l'espace PCA.
        face_vector : vecteur 1D (10000,)
        Retourne : vecteur projeté (k,)
        """
        centered = face_vector.astype(np.float64) - self.mean
        return centered @ self.eigenvectors  # (k,)

    def train(self, dataset_path):
        """
        Pipeline complet d'entraînement :
        1. Charger le dataset
        2. Calculer la PCA
        3. Projeter tous les visages d'entraînement
        """
        X, y = self.load_dataset(dataset_path)
        if X.shape[0] == 0:
            raise ValueError("Aucune image chargée. Vérifiez le chemin du dataset.")
        self.compute_pca(X)
        # Projeter toutes les images d'entraînement
        self.projections = np.array([self.project(x) for x in X])
        self.labels = y
        return X, y

    def recognize(self, image_path, threshold=3000.0):
        """
        Reconnaissance d'un visage à partir d'une image test.
        Retourne : (identité, distance_min, décision, image_annotée)
        """
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image non trouvée : {image_path}")

        face, rect = self.detect_face_with_rect(image)
        if face is None:
            return None, None, "No Face Detected", image

        # Projection
        face_vector = face.flatten().astype(np.float64)
        test_proj = self.project(face_vector)

        # Calcul des distances euclidiennes
        distances = np.linalg.norm(self.projections - test_proj, axis=1)
        min_idx = np.argmin(distances)
        min_dist = distances[min_idx]
        identity = self.labels[min_idx]

        decision = "Match" if min_dist < threshold else "No Match"

        # Annotation de l'image
        annotated = image.copy()
        if rect is not None:
            x, y, w, h = rect
            color = (0, 255, 0) if decision == "Match" else (0, 0, 255)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            label_text = f"{identity} ({min_dist:.0f})" if decision == "Match" else f"Inconnu ({min_dist:.0f})"
            cv2.putText(annotated, label_text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(annotated, decision, (x, y + h + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        return identity, min_dist, decision, annotated
