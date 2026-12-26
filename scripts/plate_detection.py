"""Train a fixed-slot single-class plate detector.

Labels remain YOLO normalized [x_center, y_center, width, height].
Class IDs are validated but are not included in the coordinate tensors.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf


IMAGE_SIZE = (640, 640)


def find_project_root():
    current = Path.cwd()
    for directory in (current, *current.parents):
        if (directory / "datasets").is_dir():
            return directory
    return current


PROJECT_ROOT = find_project_root()
DATA_DIR = PROJECT_ROOT / "datasets" / "License-Plate-Data"


def build_dataframe(images_dir: Path, labels_dir: Path, split: str):
    image_by_stem = {
        path.stem: path for path in images_dir.iterdir() if path.is_file()
    }
    label_by_stem = {
        path.stem: path for path in labels_dir.glob("*.txt")
    }

    common_stems = sorted(set(image_by_stem) & set(label_by_stem))
    missing_images = sorted(set(label_by_stem) - set(image_by_stem))
    missing_labels = sorted(set(image_by_stem) - set(label_by_stem))
    if missing_images:
        print(f"{split}: labels without images: {missing_images}")
    if missing_labels:
        print(f"{split}: images without labels: {missing_labels}")

    rows = []
    for stem in common_stems:
        label_path = label_by_stem[stem]
        coordinates = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            values = line.split()
            if not values:
                continue
            class_id = int(values[0])
            if class_id != 0:
                raise ValueError(
                    f"{label_path} contains class_id {class_id}; "
                    "this script supports single-class plate detection."
                )
            if len(values) != 5:
                raise ValueError(f"Invalid YOLO label in {label_path}: {line}")

            box = np.asarray([float(value) for value in values[1:5]])
            if np.any(~np.isfinite(box)) or np.any((box < 0) | (box > 1)):
                raise ValueError(f"Invalid normalized coordinates in {label_path}: {line}")
            coordinates.append(box)

        rows.append({
            "image_path": image_by_stem[stem],
            "coordinates": np.asarray(coordinates, dtype=np.float32),
            "split": split,
        })
    return pd.DataFrame(rows)


def make_dataset(df, max_boxes, batch_size, shuffle):
    image_paths = np.asarray([str(row.image_path) for row in df.itertuples()], dtype=str)
    boxes = np.zeros((len(df), max_boxes, 5), dtype=np.float32)
    masks = np.zeros((len(df), max_boxes), dtype=np.float32)

    for row_index, row in enumerate(df.itertuples()):
        coordinates = row.coordinates
        if len(coordinates) > max_boxes:
            raise ValueError(
                f"{row.image_path} has {len(coordinates)} boxes, "
                f"but max_boxes={max_boxes}"
            )
        boxes[row_index, :len(coordinates), :4] = coordinates
        boxes[row_index, :len(coordinates), 4] = 1.0
        masks[row_index, :len(coordinates)] = 1.0

    dataset = tf.data.Dataset.from_tensor_slices((image_paths, boxes, masks))

    def load_image(image_path, boxes_with_mask, masks):
        image = tf.io.read_file(image_path)
        image = tf.image.decode_image(
            image, channels=3, expand_animations=False
        )
        image.set_shape((None, None, 3))
        image = tf.image.convert_image_dtype(image, tf.float32)
        image = tf.image.resize(image, IMAGE_SIZE)
        return image, {
            "boxes": boxes_with_mask,
            "box_mask": masks,
        }

    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(df), reshuffle_each_iteration=True)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def masked_coordinate_loss(y_true, y_pred):
    # y_true's fifth value is the occupancy mask.
    true_boxes = y_true[..., :4]
    mask = y_true[..., 4:5]
    difference = tf.abs(true_boxes - y_pred)
    huber = tf.where(
        difference < 1.0,
        0.5 * tf.square(difference),
        difference - 0.5,
    )
    weighted = huber * mask
    normalizer = tf.maximum(
        tf.reduce_sum(mask) * tf.cast(tf.shape(true_boxes)[-1], tf.float32),
        1.0,
    )
    return tf.reduce_sum(weighted) / normalizer


def build_model(max_boxes):
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
    x = tf.keras.layers.Rescaling(1.0)(inputs)

    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(128, 1, activation="relu")(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    boxes = tf.keras.layers.Dense(max_boxes * 4, name="boxes_flat")(x)
    boxes = tf.keras.layers.Reshape((max_boxes, 4), name="boxes")(boxes)
    boxes = tf.keras.layers.Activation("sigmoid", name="normalized_boxes")(boxes)
    box_mask = tf.keras.layers.Dense(max_boxes, name="box_mask")(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs={"boxes": boxes, "box_mask": box_mask},
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss={
            "boxes": masked_coordinate_loss,
            "box_mask": tf.keras.losses.BinaryCrossentropy(from_logits=True),
        },
        loss_weights={"boxes": 1.0, "box_mask": 1.0},
    )
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Train the plate detector")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    train_df = build_dataframe(
        DATA_DIR / "train" / "images",
        DATA_DIR / "train" / "labels",
        "train",
    )
    test_df = build_dataframe(
        DATA_DIR / "test" / "images",
        DATA_DIR / "test" / "labels",
        "test",
    )
    if train_df.empty or test_df.empty:
        raise FileNotFoundError(f"No usable train/test data under {DATA_DIR}")

    train_lengths = train_df["coordinates"].map(len)
    test_lengths = test_df["coordinates"].map(len)
    max_boxes = max(int(train_lengths.max()), int(test_lengths.max()))
    train_dataset = make_dataset(
        train_df, max_boxes, args.batch_size, shuffle=True
    )
    test_dataset = make_dataset(
        test_df, max_boxes, args.batch_size, shuffle=False
    )

    model = build_model(max_boxes)
    model.summary()
    model.fit(
        train_dataset,
        validation_data=test_dataset,
        epochs=args.epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=10,
                restore_best_weights=True,
            )
        ],
    )

    output = args.output or (
        PROJECT_ROOT / "ml_service" / "models" / "plate_rec_model_fixed.keras"
    )
    output = output if output.is_absolute() else (PROJECT_ROOT / output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    print(f"Saved fixed-slot plate detector to {output}")


if __name__ == "__main__":
    main()
