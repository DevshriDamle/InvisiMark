# Improved Training Script with Focal Loss, Upsampling, and Threshold Tuning

import pandas as pd
import numpy as np
import tensorflow as tf

import os
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score, accuracy_score
import seaborn as sns
import tensorflow_addons as tfa
from sklearn.utils import resample

from tensorflow.keras.callbacks import ReduceLROnPlateau


# === STEP 1: Load Metadata ===
metadata_path = 'metadata/metadata.csv'
df = pd.read_csv(metadata_path)
df.rename(columns={'isic_id': 'image_id'}, inplace=True)
df['label'] = df['diagnosis_1'].apply(lambda x: 1 if str(x).strip().lower() == 'malignant' else 0)

# === STEP 2: Upsample Malignant Class ===
malignant = df[df['label'] == 1]
benign = df[df['label'] == 0]
malignant_upsampled = resample(malignant, replace=True, n_samples=len(benign)//2, random_state=42)
df_balanced = pd.concat([benign, malignant_upsampled])

# === STEP 3: Load Images ===
image_dir = 'data/'
img_size = (224, 224)
X = []
y = []

print("Loading and processing images...")

for _, row in df_balanced.iterrows():
    img_path_jpg = os.path.join(image_dir, row['image_id'] + '.jpg')
    img_path_png = os.path.join(image_dir, row['image_id'] + '.png')

    img_path = img_path_jpg if os.path.exists(img_path_jpg) else img_path_png
    if not os.path.exists(img_path): continue

    try:
        img = load_img(img_path, target_size=img_size)
        img = img_to_array(img) / 255.0
        X.append(img)
        y.append(row['label'])
    except Exception as e:
        print(f"Error loading image {img_path}: {e}")

X = np.array(X)
y = np.array(y)

print(f"Loaded {len(X)} images successfully.")

# === STEP 4: Train-Test Split ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# === STEP 5: Build CNN Model ===
base_model = MobileNetV2(include_top=False, input_shape=(224, 224, 3), weights='imagenet')
# base_model.trainable = False #previous version
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
output = Dense(1, activation='sigmoid')(x)
model = Model(inputs=base_model.input, outputs=output)

# === STEP 6: Compile with Focal Loss ===
model.compile(optimizer=Adam(learning_rate=0.0001),
              loss=tfa.losses.SigmoidFocalCrossEntropy(alpha=0.75, gamma=2.0),
              metrics=['accuracy', tf.keras.metrics.AUC()])

# === STEP 7: Train Model ===
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
checkpoint = ModelCheckpoint("model/cnn_model.h5", save_best_only=True, monitor="val_accuracy", mode="max")

#to adjust learning rate dynamically
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)

# history = model.fit(X_train, y_train,
#                     validation_data=(X_test, y_test),
#                     epochs=25,
#                     batch_size=32,
#                     callbacks=[checkpoint, early_stop])

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=25,
    batch_size=32,
    callbacks=[checkpoint, early_stop, reduce_lr]
)

# === STEP 8: Plot Training Results ===
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig("model/training_plot.png")
plt.show()

print("Training completed. Model saved to 'model/cnn_model.h5'.")

# === STEP 9: Predict and Evaluate ===
y_pred_prob = model.predict(X_test).flatten()
y_pred = (y_pred_prob > 0.45).astype(int)  # Threshold tuning

y_test = np.array(y_test)

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Benign", "Malignant"]))

acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_prob)

print(f"✅ Accuracy       : {acc * 100:.2f}%")
print(f"✅ F1 Score       : {f1:.4f}")
print(f"✅ ROC AUC Score  : {auc:.4f}")

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["Benign", "Malignant"], yticklabels=["Benign", "Malignant"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("model/confusion_matrix.png")
plt.show()





# import pandas as pd
# import numpy as np
# import os
# from tensorflow.keras.preprocessing.image import load_img, img_to_array
# from tensorflow.keras.applications import MobileNetV2
# from tensorflow.keras.models import Model
# from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
# from tensorflow.keras.optimizers import Adam
# from tensorflow.keras.callbacks import ModelCheckpoint
# from sklearn.model_selection import train_test_split
# import matplotlib.pyplot as plt
# from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score, accuracy_score
# import seaborn as sns

# # === STEP 1: Load Metadata ===
# metadata_path = 'metadata/metadata.csv'
# df = pd.read_csv(metadata_path)

# # Rename image ID column for consistency
# df.rename(columns={'isic_id': 'image_id'}, inplace=True)

# # === STEP 2: Assign Labels ===
# # Label: 1 = Malignant, 0 = Benign
# df['label'] = df['diagnosis_1'].apply(lambda x: 1 if str(x).strip().lower() == 'malignant' else 0)

# # === STEP 3: Load Images ===
# image_dir = 'data/'
# img_size = (224, 224)

# X = []
# y = []

# print("Loading and processing images...")

# for _, row in df.iterrows():
#     img_path_jpg = os.path.join(image_dir, row['image_id'] + '.jpg')
#     img_path_png = os.path.join(image_dir, row['image_id'] + '.png')

#     if os.path.exists(img_path_jpg):
#         img_path = img_path_jpg
#     elif os.path.exists(img_path_png):
#         img_path = img_path_png
#     else:
#         continue  # Skip missing images

#     try:
#         img = load_img(img_path, target_size=img_size)
#         img = img_to_array(img) / 255.0
#         X.append(img)
#         y.append(row['label'])
#     except Exception as e:
#         print(f"Error loading image {img_path}: {e}")

# X = np.array(X)
# y = np.array(y)

# print(f"Loaded {len(X)} images successfully.")

# # === STEP 4: Train-Test Split ===
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # === STEP 5: Build CNN Model ===
# base_model = MobileNetV2(include_top=False, input_shape=(224, 224, 3), weights='imagenet')
# base_model.trainable = False  # Freeze the base model

# x = GlobalAveragePooling2D()(base_model.output)
# output = Dense(1, activation='sigmoid')(x)  # Binary classification

# model = Model(inputs=base_model.input, outputs=output)

# model.compile(optimizer=Adam(learning_rate=0.0001),
#               loss='binary_crossentropy',
#               metrics=['accuracy'])

# # === STEP 6: Train Model ===
# checkpoint = ModelCheckpoint("model/cnn_model.h5", save_best_only=True, monitor="val_accuracy", mode="max")

# history = model.fit(X_train, y_train,
#                     validation_data=(X_test, y_test),
#                     epochs=25,
#                     batch_size=32,
#                     callbacks=[checkpoint])

# # === STEP 7: Plot Training Results ===
# plt.figure(figsize=(10, 4))

# # Accuracy plot
# plt.subplot(1, 2, 1)
# plt.plot(history.history['accuracy'], label='Train Accuracy')
# plt.plot(history.history['val_accuracy'], label='Val Accuracy')
# plt.title("Accuracy")
# plt.xlabel("Epoch")
# plt.ylabel("Accuracy")
# plt.legend()

# # Loss plot
# plt.subplot(1, 2, 2)
# plt.plot(history.history['loss'], label='Train Loss')
# plt.plot(history.history['val_loss'], label='Val Loss')
# plt.title("Loss")
# plt.xlabel("Epoch")
# plt.ylabel("Loss")
# plt.legend()

# plt.tight_layout()
# plt.savefig("model/training_plot.png")
# plt.show()

# print("Training completed. Model saved to 'model/cnn_model.h5'.")


# # === Predict on test set ===
# y_pred_prob = model.predict(X_test).flatten()
# y_pred = (y_pred_prob > 0.5).astype(int)

# # === Add this BELOW ===
# # Ensure y_test is a NumPy array
# y_test = np.array(y_test)

# # === Evaluation Metrics ===
# print("\n📊 Classification Report:")
# print(classification_report(y_test, y_pred, target_names=["Benign", "Malignant"]))

# acc = accuracy_score(y_test, y_pred)
# f1 = f1_score(y_test, y_pred)
# auc = roc_auc_score(y_test, y_pred_prob)

# print(f"✅ Accuracy       : {acc * 100:.2f}%")
# print(f"✅ F1 Score       : {f1:.4f}")
# print(f"✅ ROC AUC Score  : {auc:.4f}")

# # === Confusion Matrix ===
# cm = confusion_matrix(y_test, y_pred)
# plt.figure(figsize=(6, 4))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#             xticklabels=["Benign", "Malignant"],
#             yticklabels=["Benign", "Malignant"])
# plt.title("Confusion Matrix")
# plt.xlabel("Predicted")
# plt.ylabel("Actual")
# plt.savefig("model/confusion_matrix.png")
# plt.show()

