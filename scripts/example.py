import argparse
import random
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "notebooks" / "plate_rec_model.keras"
IMAGE_SIZE = 640
THRESHOLD = 0.5


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the saved plate detector on an image."
    )
    parser.add_argument(
        "image",
        nargs="?",
        type=Path,
        help="Path to an image to validate (random dataset image if omitted)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.image is None:
        image_files = [
            path
            for path in (PROJECT_ROOT / "datasets").rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        if not image_files:
            raise FileNotFoundError(
                f"No JPG or PNG images found under {PROJECT_ROOT / 'datasets'}"
            )
        image_path = random.choice(image_files)
    else:
        image_path = args.image.expanduser()
    if not image_path.is_absolute():
        image_path = (Path.cwd() / image_path).resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH)

    # Keep the resized image for both inference and display. Training currently
    # resizes without preserving aspect ratio, so training coordinates correspond
    # to this 640x640 interpretation.
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"OpenCV could not read image: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, (IMAGE_SIZE, IMAGE_SIZE))
    model_input = resized.astype(np.float32) / 255.0
    model_input = np.expand_dims(model_input, axis=0)

    predictions = model.predict(model_input, verbose=0)
    boxes = np.asarray(predictions["boxes"][0])  # Notebook layout: (slots, 5)
    mask_logits = np.asarray(predictions["box_mask"][0]).reshape(-1)
    occupancy = tf.sigmoid(mask_logits).numpy().reshape(-1)

    cropped_plates = []
    detections = []

    print(f"Image: {image_path}")
    print(f"Threshold: {THRESHOLD}")
    print("Slot probabilities:")
    for index, probability in enumerate(occupancy):
        print(f"  slot {index}: {probability:.6f}")

    for box, probability in zip(boxes, occupancy):
        if probability < THRESHOLD:
            continue

        # The notebook stores [class_id, cx, cy, width, height].
        # The notebook's "boxes" Dense output has no sigmoid activation, so
        # interpret all coordinates as raw model outputs rather than sigmoid
        # outputs.
        class_id, cx, cy, width, height = box
        cx *= IMAGE_SIZE
        cy *= IMAGE_SIZE
        width *= IMAGE_SIZE
        height *= IMAGE_SIZE

        left = int(cx - width / 2)
        top = int(cy - height / 2)
        right = int(cx + width / 2)
        bottom = int(cy + height / 2)

        # Prevent OpenCV from receiving coordinates outside the resized image.
        left = max(0, left)
        top = max(0, top)
        right = min(IMAGE_SIZE, right)
        bottom = min(IMAGE_SIZE, bottom)

        if right <= left or bottom <= top:
            continue

        cv2.rectangle(resized, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(
            resized,
            f"plate {probability:.2f}",
            (left, max(top - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        plate = resized[top:bottom, left:right].copy()
        cropped_plates.append(plate)
        detections.append(
            {
                "box": [left, top, right, bottom],
                "probability": float(probability),
                "class_id": float(class_id),
            }
        )

    print(f"Detections above threshold: {len(detections)}")
    for index, detection in enumerate(detections):
        left, top, right, bottom = detection["box"]
        print(
            f"  detection {index + 1}: "
            f"probability={detection['probability']:.6f}, "
            f"class_id={detection['class_id']:.1f}, "
            f"pixels=({left}, {top}, {right}, {bottom})"
        )

    if "agg" not in matplotlib.get_backend().lower():
        # Display the original full image with predicted boxes.
        plt.figure(figsize=(12, 8))
        plt.imshow(resized)
        plt.axis("off")
        plt.title("Detected plate boxes")
        plt.show()

        # Display each detected plate crop.
        for index, plate in enumerate(cropped_plates):
            plt.figure(figsize=(8, 3))
            plt.imshow(plate)
            plt.axis("off")
            plt.title(f"Detected plate crop {index + 1}")
            plt.show()

if __name__ == "__main__":
    main()