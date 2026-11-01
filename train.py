import tensorflow as tf

from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

import json
import os
import numpy as np


# =========================================================
# SETTINGS
# =========================================================

IMG_SIZE = (224, 224)

BATCH_SIZE = 32

EPOCHS = 15

DATASET_DIR = "dataset"

MODEL_PATH = "models/image_classifier.keras"

CLASS_NAMES_PATH = "models/class_names.json"

PERFORMANCE_PATH = "models/performance.json"


# =========================================================
# BUILD CNN MODEL
# =========================================================

def build_model(num_classes):

    # MobileNetV2 is a pretrained CNN
    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )

    # Freeze pretrained layers
    base_model.trainable = False


    model = models.Sequential([

        base_model,

        layers.GlobalAveragePooling2D(),

        layers.BatchNormalization(),

        layers.Dropout(0.3),

        layers.Dense(
            256,
            activation="relu"
        ),

        layers.Dropout(0.2),

        layers.Dense(
            num_classes,
            activation="softmax"
        )

    ])


    model.compile(

        optimizer="adam",

        loss="categorical_crossentropy",

        metrics=["accuracy"]

    )


    return model


# =========================================================
# TRAINING
# =========================================================

def train():

    # -----------------------------------------------------
    # Check dataset
    # -----------------------------------------------------

    train_path = os.path.join(
        DATASET_DIR,
        "train"
    )

    validation_path = os.path.join(
        DATASET_DIR,
        "validation"
    )

    test_path = os.path.join(
        DATASET_DIR,
        "test"
    )


    if not os.path.exists(train_path):

        print(
            "ERROR: dataset/train folder not found!"
        )

        return


    if not os.path.exists(validation_path):

        print(
            "ERROR: dataset/validation folder not found!"
        )

        return


    if not os.path.exists(test_path):

        print(
            "ERROR: dataset/test folder not found!"
        )

        return


    # =====================================================
    # DATA AUGMENTATION
    # =====================================================

    train_datagen = ImageDataGenerator(

        rescale=1.0 / 255,

        rotation_range=20,

        width_shift_range=0.1,

        height_shift_range=0.1,

        zoom_range=0.2,

        horizontal_flip=True,

        shear_range=0.1

    )


    validation_datagen = ImageDataGenerator(

        rescale=1.0 / 255

    )


    test_datagen = ImageDataGenerator(

        rescale=1.0 / 255

    )


    # =====================================================
    # TRAIN DATA
    # =====================================================

    train_gen = train_datagen.flow_from_directory(

        train_path,

        target_size=IMG_SIZE,

        batch_size=BATCH_SIZE,

        class_mode="categorical",

        shuffle=True

    )


    # =====================================================
    # VALIDATION DATA
    # =====================================================

    val_gen = validation_datagen.flow_from_directory(

        validation_path,

        target_size=IMG_SIZE,

        batch_size=BATCH_SIZE,

        class_mode="categorical",

        shuffle=False

    )


    # =====================================================
    # TEST DATA
    # =====================================================

    test_gen = test_datagen.flow_from_directory(

        test_path,

        target_size=IMG_SIZE,

        batch_size=BATCH_SIZE,

        class_mode="categorical",

        shuffle=False

    )


    # =====================================================
    # CLASS NAMES
    # =====================================================

    class_names = {
        str(v): k
        for k, v in train_gen.class_indices.items()
    }


    print("\n===================================")

    print("CLASSES")

    print("===================================")

    print(class_names)


    os.makedirs(
        "models",
        exist_ok=True
    )


    with open(
        CLASS_NAMES_PATH,
        "w"
    ) as f:

        json.dump(
            class_names,
            f,
            indent=4
        )


    # =====================================================
    # BUILD MODEL
    # =====================================================

    model = build_model(
        len(class_names)
    )


    print("\n===================================")

    print("MODEL SUMMARY")

    print("===================================\n")


    model.summary()


    # =====================================================
    # CALLBACKS
    # =====================================================

    checkpoint = callbacks.ModelCheckpoint(

        MODEL_PATH,

        monitor="val_accuracy",

        save_best_only=True,

        mode="max",

        verbose=1

    )


    early_stopping = callbacks.EarlyStopping(

        monitor="val_loss",

        patience=4,

        restore_best_weights=True,

        verbose=1

    )


    reduce_lr = callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.2,

        patience=2,

        min_lr=0.00001,

        verbose=1

    )


    # =====================================================
    # TRAIN MODEL
    # =====================================================

    print("\n===================================")

    print("STARTING CNN TRAINING")

    print("===================================\n")


    history = model.fit(

        train_gen,

        validation_data=val_gen,

        epochs=EPOCHS,

        callbacks=[
            checkpoint,
            early_stopping,
            reduce_lr
        ]

    )


    # =====================================================
    # LOAD BEST MODEL
    # =====================================================

    print("\nLoading best model...")


    model = tf.keras.models.load_model(
        MODEL_PATH
    )


    # =====================================================
    # TEST MODEL
    # =====================================================

    print("\n===================================")

    print("TESTING MODEL")

    print("===================================\n")


    test_gen.reset()


    predictions = model.predict(
        test_gen,
        verbose=1
    )


    predicted_classes = np.argmax(
        predictions,
        axis=1
    )


    true_classes = test_gen.classes


    # =====================================================
    # PERFORMANCE METRICS
    # =====================================================

    accuracy = accuracy_score(

        true_classes,

        predicted_classes

    )


    precision = precision_score(

        true_classes,

        predicted_classes,

        average="weighted",

        zero_division=0

    )


    recall = recall_score(

        true_classes,

        predicted_classes,

        average="weighted",

        zero_division=0

    )


    f1 = f1_score(

        true_classes,

        predicted_classes,

        average="weighted",

        zero_division=0

    )


    # =====================================================
    # CONFUSION MATRIX
    # =====================================================

    cm = confusion_matrix(

        true_classes,

        predicted_classes

    )


    # =====================================================
    # PRINT RESULTS
    # =====================================================

    print("\n===================================")

    print("FINAL MODEL PERFORMANCE")

    print("===================================")


    print(
        f"\nAccuracy  : {accuracy * 100:.2f}%"
    )


    print(
        f"Precision : {precision * 100:.2f}%"
    )


    print(
        f"Recall    : {recall * 100:.2f}%"
    )


    print(
        f"F1 Score  : {f1 * 100:.2f}%"
    )


    print("\nConfusion Matrix:")

    print(cm)


    # =====================================================
    # TRAINING HISTORY
    # =====================================================

    training_accuracy = [
        float(x)
        for x in history.history["accuracy"]
    ]


    validation_accuracy = [
        float(x)
        for x in history.history["val_accuracy"]
    ]


    training_loss = [
        float(x)
        for x in history.history["loss"]
    ]


    validation_loss = [
        float(x)
        for x in history.history["val_loss"]
    ]


    # =====================================================
    # PERFORMANCE JSON
    # =====================================================

    performance = {

        "accuracy":
            float(accuracy * 100),

        "precision":
            float(precision * 100),

        "recall":
            float(recall * 100),

        "f1_score":
            float(f1 * 100),

        "classes":
            list(
                class_names.values()
            ),

        "confusion_matrix":
            cm.tolist(),

        "epochs":
            list(
                range(
                    1,
                    len(training_accuracy) + 1
                )
            ),

        "training_accuracy":
            training_accuracy,

        "validation_accuracy":
            validation_accuracy,

        "training_loss":
            training_loss,

        "validation_loss":
            validation_loss

    }


    # =====================================================
    # SAVE PERFORMANCE
    # =====================================================

    with open(
        PERFORMANCE_PATH,
        "w"
    ) as f:

        json.dump(

            performance,

            f,

            indent=4

        )


    # =====================================================
    # COMPLETE
    # =====================================================

    print("\n===================================")

    print("TRAINING COMPLETE")

    print("===================================")


    print(
        "\nModel:"
    )

    print(
        MODEL_PATH
    )


    print(
        "\nClass names:"
    )

    print(
        CLASS_NAMES_PATH
    )


    print(
        "\nPerformance:"
    )

    print(
        PERFORMANCE_PATH
    )


    print(
        "\nYou can now start Flask:"
    )

    print(
        "python app.py"
    )


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    train()