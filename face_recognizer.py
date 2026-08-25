import os
import sys
import bz2
import json

import cv2
import dlib
import numpy as np
import requests

MODELS = {
    "shape_predictor_68_face_landmarks.dat": "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2",
    "dlib_face_recognition_resnet_model_v1.dat": "http://dlib.net/files/dlib_face_recognition_resnet_model_v1.dat.bz2",
}

FACE_DB_PATH = "known_faces.json"
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Landmark index ranges (dlib's 68-point model) used to draw connected contours
# instead of loose dots, so the jaw/brows/nose/eyes/lips are actually visible.
LANDMARK_GROUPS = {
    "jaw": (list(range(0, 17)), False),
    "right_eyebrow": (list(range(17, 22)), False),
    "left_eyebrow": (list(range(22, 27)), False),
    "nose_bridge": (list(range(27, 31)), False),
    "nose_bottom": (list(range(31, 36)), False),
    "right_eye": (list(range(36, 42)), True),
    "left_eye": (list(range(42, 48)), True),
    "outer_lip": (list(range(48, 60)), True),
    "inner_lip": (list(range(60, 68)), True),
}


# --- MODEL DOWNLOAD ---

def download_and_extract(model_name, url):
    if os.path.exists(model_name):
        return

    bz2_name = model_name + ".bz2"
    print(f"Downloading {model_name}...")
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    with open(bz2_name, "wb") as fw:
        for chunk in response.iter_content(chunk_size=8192):
            fw.write(chunk)

    print(f"Extracting {model_name}...")
    with bz2.BZ2File(bz2_name) as fr, open(model_name, "wb") as fw:
        fw.write(fr.read())
    os.remove(bz2_name)
    print(f"{model_name} ready.\n")


def ensure_models():
    for model_file, model_url in MODELS.items():
        download_and_extract(model_file, model_url)


def load_engine():
    ensure_models()
    print("Loading neural network models...")
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
    facerec = dlib.face_recognition_model_v1("dlib_face_recognition_resnet_model_v1.dat")
    return detector, predictor, facerec


# --- CAMERA SELECTION ---

def list_available_cameras(max_to_probe=5):
    """Probe camera indices and return the ones that actually open."""
    available = []
    for index in range(max_to_probe):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                available.append((index, width, height))
        cap.release()
    return available


def select_camera():
    print("\nScanning for connected cameras...")
    cameras = list_available_cameras()

    if not cameras:
        raise RuntimeError("No working camera found on this system.")

    if len(cameras) == 1:
        index, width, height = cameras[0]
        print(f"Using the only camera found: Camera {index} ({width}x{height})")
        return index

    print("\nMultiple cameras detected. Choose one:")
    for i, (index, width, height) in enumerate(cameras):
        print(f"  [{i}] Camera {index}  ({width}x{height})")

    while True:
        choice = input(f"Select camera [0-{len(cameras) - 1}]: ").strip()
        if choice.isdigit() and 0 <= int(choice) < len(cameras):
            return cameras[int(choice)][0]
        print("Invalid selection, try again.")


def open_camera(camera_index):
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    return cap


def capture_from_webcam(camera_index, save_path="target.jpg", window_title="Camera - Press SPACE to capture"):
    """Show a live, high-resolution preview and capture a frame on SPACE."""
    cap = open_camera(camera_index)
    print(f"\nCamera live. Press SPACE to capture, ESC to cancel. ({window_title})")

    captured_frame = None
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                raise RuntimeError("Failed to read frame from webcam.")

            display_frame = frame.copy()
            cv2.putText(display_frame, "SPACE = capture   ESC = cancel",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(window_title, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                raise RuntimeError("Capture cancelled by user.")
            if key == 32:  # SPACE
                captured_frame = frame
                break
    finally:
        cap.release()
        cv2.destroyWindow(window_title)

    cv2.imwrite(save_path, captured_frame)
    print(f"Photo captured and saved to '{save_path}'.\n")
    return captured_frame


# --- IMAGE / FACE PROCESSING ---

def load_image(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"'{image_path}' not found!")

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"'{image_path}' exists but could not be read as an image (corrupt or unsupported format).")

    return image


def detect_faces(detector, gray_image):
    return detector(gray_image, 1)


def draw_bounding_box(image, face, label):
    x, y, w, h = (face.left(), face.top(), face.width(), face.height())
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(image, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


def draw_landmarks(image, shape):
    """Draw all 68 points AND connect them into visible facial contours."""
    points = [(shape.part(i).x, shape.part(i).y) for i in range(68)]

    for indices, closed in LANDMARK_GROUPS.values():
        contour = np.array([points[i] for i in indices], dtype=np.int32)
        cv2.polylines(image, [contour], isClosed=closed, color=(0, 255, 255), thickness=1)

    for (px, py) in points:
        cv2.circle(image, (px, py), 2, (0, 0, 255), -1)


def get_embedding(facerec, image, shape):
    face_descriptor = facerec.compute_face_descriptor(image, shape)
    return np.array(face_descriptor)


def compare_faces(vector1, vector2, threshold=0.6):
    """Euclidean distance between two 128-d embeddings; True if same person."""
    vector1 = np.asarray(vector1)
    vector2 = np.asarray(vector2)
    if vector1.shape != (128,) or vector2.shape != (128,):
        raise ValueError("Both vectors must be 128-dimensional face embeddings.")

    distance = np.linalg.norm(vector1 - vector2)
    is_match = distance <= threshold
    return is_match, distance


def analyze_image(engine, image, window_title="Face Recognition Engine - Step Analysis", show=True):
    """Run detection -> landmarks -> embedding on one image. Returns list of embeddings."""
    detector, predictor, facerec = engine
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    print("\n[Step 1] Scanning for faces...")
    faces = detect_faces(detector, gray)

    if len(faces) == 0:
        print("No faces detected in the image.")
        return []

    embeddings = []
    for index, face in enumerate(faces):
        label = f"Face #{index + 1}"
        print(f"-> Processing {label}")

        draw_bounding_box(image, face, label)

        print("[Step 2] Mapping 68 facial landmark coordinates...")
        shape = predictor(gray, face)
        draw_landmarks(image, shape)

        print("[Step 3] Generating 128-dimensional embedding vector...")
        vector_128d = get_embedding(facerec, image, shape)
        embeddings.append(vector_128d)

        print("\n--- 128-DIMENSIONAL NUMERICAL SIGNATURE ---")
        print(vector_128d)
        print(f"Total vector length: {len(vector_128d)}")
        print("-------------------------------------------\n")

    if show:
        cv2.imshow(window_title, image)
        print("Press any key on the image window to continue.")
        cv2.waitKey(0)
        cv2.destroyWindow(window_title)

    return embeddings


# --- FACE DATABASE (enrollment) ---

def load_face_db():
    if not os.path.exists(FACE_DB_PATH):
        return {}
    with open(FACE_DB_PATH, "r") as f:
        raw = json.load(f)
    return {name: np.array(vec) for name, vec in raw.items()}


def save_face_db(db):
    raw = {name: vec.tolist() for name, vec in db.items()}
    with open(FACE_DB_PATH, "w") as f:
        json.dump(raw, f)


def enroll_face(engine, camera_index):
    name = input("Enter a name to enroll: ").strip()
    if not name:
        print("Name cannot be empty. Enrollment cancelled.")
        return

    image = capture_from_webcam(camera_index, save_path=f"enroll_{name}.jpg",
                                 window_title=f"Enroll '{name}' - Press SPACE to capture")
    embeddings = analyze_image(engine, image, window_title="Enrollment Preview")

    if not embeddings:
        print("No face detected during enrollment. Please try again with better lighting/framing.")
        return
    if len(embeddings) > 1:
        print("Multiple faces detected. Please enroll one person at a time.")
        return

    db = load_face_db()
    db[name] = embeddings[0]
    save_face_db(db)
    print(f"\nEnrolled '{name}' successfully. ({len(db)} face(s) in database)\n")


def scan_and_unlock(engine, camera_index, threshold=0.6):
    db = load_face_db()
    if not db:
        print("\nNo enrolled faces found. Please enroll a face first (option 1).\n")
        return

    image = capture_from_webcam(camera_index, save_path="scan_attempt.jpg",
                                 window_title="Scan Face - Press SPACE to capture")
    embeddings = analyze_image(engine, image, window_title="Scan Result")

    if not embeddings:
        print("\nNo face detected. ACCESS DENIED.\n")
        return

    scan_vector = embeddings[0]

    best_name, best_distance = None, float("inf")
    for name, known_vector in db.items():
        _, distance = compare_faces(scan_vector, known_vector, threshold)
        if distance < best_distance:
            best_name, best_distance = name, distance

    if best_distance <= threshold:
        print(f"\n[MATCH FOUND] Welcome, {best_name}! (distance={best_distance:.4f})")
        print(">>> UNLOCKED <<<\n")
    else:
        print(f"\n[NO MATCH] Closest was '{best_name}' at distance={best_distance:.4f} (threshold={threshold})")
        print(">>> ACCESS DENIED <<<\n")


# --- MAIN MENU ---

def main():
    try:
        engine = load_engine()
        camera_index = select_camera()

        while True:
            print("\n=== Face Recognition Engine ===")
            print("1) Enroll a new face")
            print("2) Scan face to unlock")
            print("3) Exit")
            choice = input("Choose an option: ").strip()

            if choice == "1":
                enroll_face(engine, camera_index)
            elif choice == "2":
                scan_and_unlock(engine, camera_index)
            elif choice == "3":
                break
            else:
                print("Invalid choice.")
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"Error: {e}")
        sys.exit(1)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
