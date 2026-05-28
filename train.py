"""
train.py — Train a skin disease classifier with EfficientNet.
Handles both grayscale (1-channel) and color (3-channel) datasets.
"""

import argparse
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
import os
import json

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="dataset", help="Path to dataset root")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--model_dir", type=str, default="saved_model")
    p.add_argument("--use_all_data", action="store_true", help="Train on ALL images (train+val) with no validation split")
    return p.parse_args()

def build_model(num_classes, img_size=224, input_channels=3):
    """Build a custom CNN model for skin disease classification."""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(img_size, img_size, 3)),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam', 
                  loss='sparse_categorical_crossentropy', 
                  metrics=['accuracy'])
    return model

def main():
    args = get_args()
    train_dir = os.path.join(args.data_dir, "train")
    val_dir = os.path.join(args.data_dir, "val")
    img_size = args.img_size

    print("Loading datasets...")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=(img_size, img_size),
        batch_size=args.batch_size,
        color_mode='rgb'
    )
    class_names = train_ds.class_names
    print("Classes detected:", class_names)

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=(img_size, img_size),
        batch_size=args.batch_size,
        color_mode='rgb'
    )

    AUTOTUNE = tf.data.AUTOTUNE
    normalization_layer = layers.Rescaling(1.0 / 255)
    
    # Data augmentation for training
    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ])

    def prepare(ds, shuffle=False, augment=False):
        ds = ds.map(lambda x, y: (normalization_layer(x), y),
                    num_parallel_calls=AUTOTUNE)
        if augment:
            ds = ds.map(lambda x, y: (augmentation(x, training=True), y),
                        num_parallel_calls=AUTOTUNE)
        if shuffle:
            ds = ds.shuffle(1000)
        return ds.prefetch(buffer_size=AUTOTUNE)

    if args.use_all_data:
        # Concatenate train and val into a single dataset for training on ALL images
        print("Using ALL images (train + val) for training...")
        full_ds = train_ds.concatenate(val_ds)
        train_ds = prepare(full_ds, shuffle=True, augment=True)
        val_ds = None
    else:
        train_ds = prepare(train_ds, shuffle=True, augment=True)
        val_ds = prepare(val_ds)

    # Detect if images are grayscale or RGB
    sample_batch = next(iter(train_ds.take(1)))[0]
    channels = sample_batch.shape[-1]
    print(f"Detected {channels}-channel images")

    print("Building model...")
    model = build_model(num_classes=len(class_names), img_size=img_size, input_channels=3)
    model.summary()

    os.makedirs(args.model_dir, exist_ok=True)
    callbacks = []
    if args.use_all_data:
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=os.path.join(args.model_dir, "best_weights.weights.h5"),
                save_best_only=True,
                save_weights_only=True,
                monitor="loss",
                mode="min"
            ),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="loss", factor=0.5, patience=4, min_lr=1e-6),
            tf.keras.callbacks.EarlyStopping(monitor="loss", patience=8, restore_best_weights=True)
        ]
    else:
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=os.path.join(args.model_dir, "best_weights.weights.h5"),
                save_best_only=True,
                save_weights_only=True,
                monitor="val_loss",
                mode="min"
            ),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
        ]

    # Compute class weights to handle class imbalance
    def compute_class_weights(root_dir, class_names):
        import math
        counts = []
        for cname in class_names:
            cdir_train = os.path.join(root_dir, "train", cname)
            cdir_val = os.path.join(root_dir, "val", cname)
            n = (len(os.listdir(cdir_train)) if os.path.isdir(cdir_train) else 0) + \
                (len(os.listdir(cdir_val)) if os.path.isdir(cdir_val) else 0)
            counts.append(max(1, n))
        total = sum(counts)
        weights = {i: total / (len(class_names) * counts[i]) for i in range(len(class_names))}
        return weights

    class_weight = compute_class_weights(args.data_dir, class_names)
    print("Class weights:", class_weight)

    print("Starting training...")
    if args.use_all_data:
        history = model.fit(train_ds, epochs=args.epochs, callbacks=callbacks, class_weight=class_weight)
    else:
        history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks, class_weight=class_weight)
    model.save(os.path.join(args.model_dir, "final_saved_model.h5"))
    print("Model saved to", args.model_dir)

    # Save training history
    history_dict = {key: [float(val) for val in values] for key, values in history.history.items()}
    with open(os.path.join(args.model_dir, "training_history.json"), "w") as f:
        json.dump(history_dict, f, indent=2)
    print("Training history saved.")

    # Save class names (plain txt and readable json map)
    class_name_map = {
        "akiec": "Actinic Keratoses and Intraepithelial Carcinoma",
        "bcc": "Basal Cell Carcinoma",
        "bkl": "Benign Keratosis",
        "df": "Dermatofibroma",
        "mel": "Melanoma",
        "nv": "Melanocytic Nevi",
        "vasc": "Vascular Lesions",
        "healthy": "Healthy",
        "lupus": "Lupus",
        "ringworm": "Ringworm",
        "scalp_infections": "Scalp Infections"
    }
    with open(os.path.join(args.model_dir, "class_names.txt"), "w") as f:
        for name in class_names:
            f.write(name + "\n")
    readable = {name: class_name_map.get(name, name.title()) for name in class_names}
    with open(os.path.join(args.model_dir, "class_names_readable.json"), "w") as f:
        json.dump(readable, f)
    print("Class names and readable names saved to model directory.")

if __name__ == "__main__":
    main()












