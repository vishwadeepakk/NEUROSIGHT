import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, GlobalMaxPooling2D,
    Dropout, BatchNormalization, Concatenate
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# FOCAL LOSS IMPLEMENTATION
# Focal loss was invented by Facebook AI Research (Lin et al. 2017)
# specifically for imbalanced classification problems.
# It adds a modulating factor (1 - p)^gamma to cross entropy.
# Easy examples (No DR predicted with 99% confidence) get
# down-weighted. Hard examples (Severe, Proliferative) get
# full attention. This is fundamentally stronger than class weights.
# gamma=2 is the standard recommended value.
# ---------------------------------------------------------------
def focal_loss(gamma=2.0, alpha=0.25):
    def loss_fn(y_true, y_pred):
        y_pred    = tf.clip_by_value(y_pred, 1e-7, 1.0)
        ce        = -y_true * tf.math.log(y_pred)
        weight    = alpha * y_true * tf.pow(1 - y_pred, gamma)
        fl        = weight * ce
        return tf.reduce_mean(tf.reduce_sum(fl, axis=-1))
    return loss_fn

# ---------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------
IMAGE_SIZE  = 260
BATCH_SIZE  = 16
NUM_CLASSES = 5
TRAIN_DIR   = "dataset/train"
VAL_DIR     = "dataset/val"
MODEL_PATH  = "model/dr_model.h5"

os.makedirs("model", exist_ok=True)

# ---------------------------------------------------------------
# DATA GENERATORS
# ---------------------------------------------------------------
train_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.efficientnet.preprocess_input,
    rotation_range=360,
    zoom_range=0.15,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.efficientnet.preprocess_input
)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    seed=42
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

print("\nClass mapping:")
print(train_generator.class_indices)

with open("model/class_indices.json", "w") as f:
    json.dump(train_generator.class_indices, f)

# Class weights for additional imbalance correction
labels = train_generator.classes
class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(labels),
    y=labels
)
class_weights = dict(enumerate(class_weights_array))
print("\nClass weights:")
for idx, weight in class_weights.items():
    print(f"  Class {idx}: {weight:.4f}")

# ---------------------------------------------------------------
# BUILD MODEL
# ---------------------------------------------------------------
base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
)
base_model.trainable = False

x      = base_model.output
avg    = GlobalAveragePooling2D()(x)
mx     = GlobalMaxPooling2D()(x)
x      = Concatenate()([avg, mx])
x      = BatchNormalization()(x)
x      = Dense(512, activation='relu')(x)
x      = Dropout(0.5)(x)
x      = Dense(256, activation='relu')(x)
x      = Dropout(0.4)(x)
x      = Dense(128, activation='relu')(x)
x      = Dropout(0.3)(x)
output = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

# Focal loss replaces categorical crossentropy
# This is the single most important change from all previous attempts
model.compile(
    optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=1e-4),
    loss=focal_loss(gamma=2.0, alpha=0.25),
    metrics=['accuracy']
)

print(f"Total parameters: {model.count_params():,}")

# ---------------------------------------------------------------
# PHASE 1 — Train classification head only
# ---------------------------------------------------------------
print("\n--- Phase 1: Training classification head with Focal Loss ---\n")

callbacks_phase1 = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=15,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

history1 = model.fit(
    train_generator,
    epochs=40,
    validation_data=val_generator,
    class_weight=class_weights,
    callbacks=callbacks_phase1
)

phase1_best = max(history1.history['val_accuracy'])
print(f"\nPhase 1 complete. Best val_accuracy: {phase1_best * 100:.2f}%")

# ---------------------------------------------------------------
# PHASE 2 — Fine-tune last 30 layers
# ---------------------------------------------------------------
print("\n--- Phase 2: Fine-tuning last 30 layers with Focal Loss ---\n")

base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=1e-5),
    loss=focal_loss(gamma=2.0, alpha=0.25),
    metrics=['accuracy']
)

callbacks_phase2 = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=20,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

history2 = model.fit(
    train_generator,
    epochs=80,
    validation_data=val_generator,
    class_weight=class_weights,
    callbacks=callbacks_phase2
)

phase2_best = max(history2.history['val_accuracy'])
print(f"\nPhase 2 complete. Best val_accuracy: {phase2_best * 100:.2f}%")

# ---------------------------------------------------------------
# FINAL EVALUATION
# ---------------------------------------------------------------
print("\n--- Final Evaluation ---")
val_loss, val_accuracy = model.evaluate(val_generator, verbose=1)
print(f"\nFinal Validation Accuracy: {val_accuracy * 100:.2f}%")
print(f"Final Validation Loss:     {val_loss:.4f}")

overall_best = max(phase1_best, phase2_best)
print(f"Best across all phases:    {overall_best * 100:.2f}%")

if val_accuracy >= 0.80:
    print("Target achieved.")
elif val_accuracy >= 0.70:
    print("Acceptable result.")
else:
    print("Below 70%.")

# ---------------------------------------------------------------
# TRAINING GRAPHS
# ---------------------------------------------------------------
all_acc      = history1.history['accuracy']     + history2.history['accuracy']
all_val_acc  = history1.history['val_accuracy'] + history2.history['val_accuracy']
all_loss     = history1.history['loss']         + history2.history['loss']
all_val_loss = history1.history['val_loss']     + history2.history['val_loss']

p1_end = len(history1.history['accuracy'])

plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.plot(all_acc,     label='Train Accuracy',     color='#4a7cf6')
plt.plot(all_val_acc, label='Validation Accuracy', color='#27ae60')
plt.axvline(x=p1_end, color='orange', linestyle='--', label='Phase 2 starts')
plt.title('Model Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(all_loss,     label='Train Loss',     color='#4a7cf6')
plt.plot(all_val_loss, label='Validation Loss', color='#e74c3c')
plt.axvline(x=p1_end, color='orange', linestyle='--', label='Phase 2 starts')
plt.title('Model Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("model/training_graph.png", dpi=150)
print("\nTraining graph saved.")
print(f"Model saved to {MODEL_PATH}")