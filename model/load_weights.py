import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, GlobalMaxPooling2D,
    Dropout, BatchNormalization, Concatenate
)

IMAGE_SIZE  = 260
NUM_CLASSES = 5

# Rebuild exact same architecture locally
base_model = EfficientNetB0(
    weights=None,
    include_top=False,
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
)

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

# Load the weights from Colab
model.load_weights("model/dr_weights.weights.h5")

# Save in local compatible format
model.save("model/dr_model.h5")
print("Model saved successfully in TF 2.13.0 compatible format.")