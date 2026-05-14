import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score
)
import json

# Load model and class mapping
model      = load_model("model/dr_model.h5")
with open("model/class_indices.json", "r") as f:
    class_indices = json.load(f)

index_to_class = {v: k for k, v in class_indices.items()}
class_names    = [index_to_class[i] for i in range(5)]

# Load validation data with same preprocessing used during training
val_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.efficientnet.preprocess_input
)

val_generator = val_datagen.flow_from_directory(
    "dataset/val",
    target_size=(260, 260),
    batch_size=16,
    class_mode='categorical',
    shuffle=False
)

# Get predictions
print("Running predictions on validation set...")
predictions  = model.predict(val_generator, verbose=1)
y_pred       = np.argmax(predictions, axis=1)
y_true       = val_generator.classes

# Calculate metrics
accuracy     = accuracy_score(y_true, y_pred)
f1_weighted  = f1_score(y_true, y_pred, average='weighted')
f1_macro     = f1_score(y_true, y_pred, average='macro')
precision_w  = precision_score(y_true, y_pred, average='weighted')
precision_m  = precision_score(y_true, y_pred, average='macro')
recall_w     = recall_score(y_true, y_pred, average='weighted')

print("\n" + "="*55)
print("         NEUROSIGHT MODEL EVALUATION RESULTS")
print("="*55)
print(f"Overall Accuracy:         {accuracy * 100:.2f}%")
print(f"Weighted F1 Score:        {f1_weighted:.4f}")
print(f"Macro F1 Score:           {f1_macro:.4f}")
print(f"Weighted Precision:       {precision_w:.4f}")
print(f"Macro Precision:          {precision_m:.4f}")
print(f"Weighted Recall:          {recall_w:.4f}")
print("="*55)

# Per class report
print("\nPer-Class Performance:")
print(classification_report(
    y_true, y_pred,
    target_names=["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
))

# Confusion matrix
print("Confusion Matrix:")
cm = confusion_matrix(y_true, y_pred)
print(cm)