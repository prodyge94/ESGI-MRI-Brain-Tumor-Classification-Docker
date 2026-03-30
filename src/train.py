"""TensorFlow training entrypoint from an exported parquet training dataset."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import tensorflow as tf
from spark_jobs.config_utils import (
    as_positive_float,
    as_positive_int,
    as_positive_int_or_none,
    load_config,
    to_abs_local_path,
)
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a baseline TensorFlow model from an exported training dataset."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="conf/train.yaml",
        help="YAML/JSON config path",
    )
    return parser.parse_args()


def _parse_image_size(value: Any) -> tuple[int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or int(value[0]) <= 0
        or int(value[1]) <= 0
    ):
        raise ValueError("`image_size` must be [height, width] with positive ints.")
    return int(value[0]), int(value[1])


def _resolve_settings(config: dict[str, Any]) -> dict[str, Any]:
    image_height, image_width = _parse_image_size(config.get("image_size", [224, 224]))
    model_output_dir = Path(str(config.get("model_output_dir", "models/baseline_cnn")))

    return {
        "input_dataset_path": str(
            config.get(
                "input_dataset_path",
                config.get(
                    "input_tfrecord_path",
                    "data/processed/training_dataset/current",
                ),
            )
        ),
        "seed": as_positive_int(config.get("seed", 42), "seed"),
        "image_height": image_height,
        "image_width": image_width,
        "batch_size": as_positive_int(config.get("batch_size", 32), "batch_size"),
        "epochs": as_positive_int(config.get("epochs", 10), "epochs"),
        "learning_rate": as_positive_float(
            config.get("learning_rate"), "learning_rate", 1e-3
        ),
        "shuffle_buffer": as_positive_int(
            config.get("shuffle_buffer", 2048), "shuffle_buffer"
        ),
        "num_classes": as_positive_int_or_none(config.get("num_classes"), "num_classes"),
        "steps_per_epoch": as_positive_int_or_none(
            config.get("steps_per_epoch"), "steps_per_epoch"
        ),
        "validation_steps": as_positive_int_or_none(
            config.get("validation_steps"), "validation_steps"
        ),
        "early_stopping_patience": as_positive_int_or_none(
            config.get("early_stopping_patience"), "early_stopping_patience"
        ),
        "model_output_dir": str(model_output_dir),
        "best_model_path": str(
            model_output_dir / str(config.get("best_model_filename", "best.keras"))
        ),
        "final_model_path": str(
            model_output_dir / str(config.get("final_model_filename", "final.keras"))
        ),
        "run_summary_path": str(
            model_output_dir
            / str(config.get("run_summary_filename", "train_run_summary.json"))
        ),
    }


def load_settings(config_path: str | None = "conf/train.yaml") -> dict[str, Any]:
    return _resolve_settings(load_config(config_path))


DATASET_SUMMARY_FILENAME = "dataset_summary.json"
TRAINING_MANIFEST_DIRNAME = "training_manifest.parquet"


def _resolve_dataset_artifact_paths(input_dataset_path: str) -> tuple[Path, Path, Path]:
    root = to_abs_local_path(input_dataset_path)
    return (
        root,
        root / TRAINING_MANIFEST_DIRNAME,
        root / DATASET_SUMMARY_FILENAME,
    )


def _load_dataset_summary(summary_path: Path) -> dict[str, Any]:
    if not summary_path.exists():
        raise FileNotFoundError(f"Required dataset summary not found: {summary_path}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def _load_split_rows(training_manifest_path: Path, split: str) -> list[dict[str, Any]]:
    if not training_manifest_path.exists():
        raise FileNotFoundError(
            f"Training manifest path not found: {training_manifest_path}"
        )

    table = pq.read_table(
        str(training_manifest_path),
        columns=["processed_bytes", "label_idx"],
        filters=[("split", "=", split)],
    )
    rows = table.to_pylist()
    return [
        {
            "processed_bytes": bytes(row["processed_bytes"]),
            "label_idx": int(row["label_idx"]),
        }
        for row in rows
        if row.get("processed_bytes") is not None and row.get("label_idx") is not None
    ]


def _load_dataset_inputs(
    input_dataset_path: str,
) -> tuple[Path, Path, dict[str, Any]]:
    dataset_root, training_manifest_path, summary_path = _resolve_dataset_artifact_paths(
        input_dataset_path
    )
    if not dataset_root.exists():
        raise FileNotFoundError(f"Training dataset root path not found: {dataset_root}")

    dataset_summary = _load_dataset_summary(summary_path)
    return dataset_root, training_manifest_path, dataset_summary


def _parse_image_bytes(
    image_bytes: tf.Tensor, image_height: int, image_width: int
) -> tf.Tensor:
    image = tf.image.decode_png(image_bytes, channels=1)

    # Verify shape
    shape = tf.shape(image)
    tf.debugging.assert_equal(
        shape[0],
        image_height,
        message="Image height mismatch in training dataset. Image height does not match target image height defined in train.yaml",
    )
    tf.debugging.assert_equal(
        shape[1],
        image_width,
        message="Image width mismatch in training dataset. Image width does not match target image width defined in train.yaml",
    )
    tf.debugging.assert_equal(
        shape[2],
        1,
        message="Image channel mismatch in training dataset. Image is not grayscale. Expected grayscale. Verify pipeline.",
    )

    image = tf.cast(image, tf.float32) / 255.0
    image.set_shape((image_height, image_width, 1))
    return image


def _build_dataset_from_rows(
    *,
    rows: list[dict[str, Any]],
    seed: int,
    image_height: int,
    image_width: int,
    batch_size: int,
    shuffle_buffer: int,
    shuffle_examples: bool,
    repeat: bool,
) -> tf.data.Dataset:
    image_bytes_values = [row["processed_bytes"] for row in rows]
    label_values = [row["label_idx"] for row in rows]

    dataset = tf.data.Dataset.from_tensor_slices((image_bytes_values, label_values))
    if shuffle_examples:
        dataset = dataset.shuffle(
            buffer_size=max(1, min(shuffle_buffer, len(label_values))),
            reshuffle_each_iteration=True,
            seed=seed,
        )
    dataset = dataset.map(
        lambda image_bytes, label: (
            _parse_image_bytes(image_bytes, image_height, image_width),
            tf.cast(label, tf.int32),
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    if repeat:
        dataset = dataset.repeat()
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def _build_model(
    *, image_height: int, image_width: int, num_classes: int, learning_rate: float
) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            # block 1
            tf.keras.layers.Input(shape=(image_height, image_width, 1)),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            
            # block 2
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

            # block 3
            tf.keras.layers.Conv2D(
                128,
                (3, 3),
                activation="relu",
                name="final_conv_features",
            ),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

            # block 4, denser layers
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(512, activation="relu"),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    return model


def run_training(settings: dict[str, Any]) -> dict[str, Any]:
    resolved = _resolve_settings(settings)
    tf.keras.utils.set_random_seed(resolved["seed"])
    dataset_root, training_manifest_path, dataset_summary = _load_dataset_inputs(
        resolved["input_dataset_path"]
    )

    rows_by_split = dataset_summary.get("rows_by_split", {})
    rows_train = int(rows_by_split.get("train", 0))
    rows_val = int(rows_by_split.get("val", 0))
    rows_test = int(rows_by_split.get("test", 0))
    label_rows = dataset_summary.get("labels", [])
    labels = {
        int(row["label_idx"])
        for row in label_rows
        if row.get("label_idx") is not None
    }

    if rows_train == 0:
        raise ValueError("No train records found in training dataset.")

    train_rows = _load_split_rows(training_manifest_path, "train")
    val_rows = _load_split_rows(training_manifest_path, "val")
    test_rows = _load_split_rows(training_manifest_path, "test")

    if not train_rows:
        raise ValueError("Training manifest contains no train rows.")

    if resolved["num_classes"] is None:
        if labels:
            num_classes = max(labels) + 1
        elif dataset_summary.get("distinct_labels") is not None:
            num_classes = int(dataset_summary["distinct_labels"])
        else:
            raise ValueError("Unable to infer `num_classes`: no labels found.")
    else:
        num_classes = int(resolved["num_classes"])

    train_ds = _build_dataset_from_rows(
        rows=train_rows,
        seed=resolved["seed"],
        image_height=resolved["image_height"],
        image_width=resolved["image_width"],
        batch_size=resolved["batch_size"],
        shuffle_buffer=resolved["shuffle_buffer"],
        shuffle_examples=True,
        repeat=True,
    )

    val_ds: tf.data.Dataset | None = None
    if val_rows:
        val_ds = _build_dataset_from_rows(
            rows=val_rows,
            seed=resolved["seed"],
            image_height=resolved["image_height"],
            image_width=resolved["image_width"],
            batch_size=resolved["batch_size"],
            shuffle_buffer=resolved["shuffle_buffer"],
            shuffle_examples=False,
            repeat=False,
        )

    model = _build_model(
        image_height=resolved["image_height"],
        image_width=resolved["image_width"],
        num_classes=num_classes,
        learning_rate=resolved["learning_rate"],
    )

    output_dir = Path(resolved["model_output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    monitor_metric = "val_accuracy" if val_ds is not None else "accuracy"
    callbacks: list[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=resolved["best_model_path"],
            monitor=monitor_metric,
            mode="max",
            save_best_only=True,
            verbose=1,
        )
    ]
    if resolved["early_stopping_patience"] is not None:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor_metric,
                mode="max",
                patience=resolved["early_stopping_patience"],
                restore_best_weights=True,
                verbose=1,
            )
        )

    fit_kwargs: dict[str, Any] = {
        "epochs": resolved["epochs"],
        "callbacks": callbacks,
    }

    if resolved["steps_per_epoch"] is not None:
        fit_kwargs["steps_per_epoch"] = resolved["steps_per_epoch"]
    else:
        fit_kwargs["steps_per_epoch"] = max(
            1, math.ceil(rows_train / resolved["batch_size"])
        )

    if val_ds is not None:
        fit_kwargs["validation_data"] = val_ds
        if resolved["validation_steps"] is not None:
            fit_kwargs["validation_steps"] = resolved["validation_steps"]
        else:
            fit_kwargs["validation_steps"] = max(
                1, math.ceil(rows_val / resolved["batch_size"])
            )

    history = model.fit(train_ds, **fit_kwargs)
    model.save(resolved["final_model_path"])

    test_metrics: dict[str, float] | None = None
    if test_rows:
        test_ds = _build_dataset_from_rows(
            rows=test_rows,
            seed=resolved["seed"],
            image_height=resolved["image_height"],
            image_width=resolved["image_width"],
            batch_size=resolved["batch_size"],
            shuffle_buffer=resolved["shuffle_buffer"],
            shuffle_examples=False,
            repeat=False,
        )
        test_metrics = {
            key: float(value)
            for key, value in model.evaluate(test_ds, verbose=1, return_dict=True).items()
        }

    summary = {
        "settings": resolved,
        "input_dataset_path_resolved": str(dataset_root),
        "dataset_summary_used": True,
        "rows_total": rows_train + rows_val + rows_test,
        "rows_train": rows_train,
        "rows_val": rows_val,
        "rows_test": rows_test,
        "num_classes_used": num_classes,
        "train_rows_loaded": len(train_rows),
        "val_rows_loaded": len(val_rows),
        "test_rows_loaded": len(test_rows),
        "history": history.history,
        "test_metrics": test_metrics,
        "best_model_path": resolved["best_model_path"],
        "final_model_path": resolved["final_model_path"],
    }
    Path(resolved["run_summary_path"]).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    args = _parse_args()
    settings = load_settings(args.config)
    result = run_training(settings)

    print("[train] settings:")
    print(json.dumps(result["settings"], indent=2))
    print(f"[train] input dataset path: {result['input_dataset_path_resolved']}")
    print(f"[train] rows total: {result['rows_total']}")
    print(f"[train] rows train: {result['rows_train']}")
    print(f"[train] rows val: {result['rows_val']}")
    print(f"[train] rows test: {result['rows_test']}")
    print(f"[train] num_classes used: {result['num_classes_used']}")
    print(f"[train] train rows loaded: {result['train_rows_loaded']}")
    print(f"[train] val rows loaded: {result['val_rows_loaded']}")
    print(f"[train] test rows loaded: {result['test_rows_loaded']}")
    print(f"[train] best model: {result['best_model_path']}")
    print(f"[train] final model: {result['final_model_path']}")


if __name__ == "__main__":
    main()
