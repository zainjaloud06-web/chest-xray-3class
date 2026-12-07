import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers, Sequential
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix

tf.random.set_seed(42)
np.random.seed(42)

# ---------- 1) تحميل الداتا ----------
base = r"C:\Users\xayn\Desktop\chest-Xrays\data_3class"
IMG_SIZE = (224, 224)
BATCH = 32

train_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(base, "train"), image_size=IMG_SIZE, batch_size=BATCH,
    label_mode="categorical", shuffle=True, seed=42)
val_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(base, "val"), image_size=IMG_SIZE, batch_size=BATCH,
    label_mode="categorical", shuffle=False)
test_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(base, "test"), image_size=IMG_SIZE, batch_size=BATCH,
    label_mode="categorical", shuffle=False)

class_names = train_ds.class_names
num_classes = len(class_names)
counts = [len(os.listdir(os.path.join(base, "train", c))) for c in class_names]
total = sum(counts)
class_weight = {i: total / (num_classes * n) for i, n in enumerate(counts)}
print(class_names, class_weight)

# ---------- 2) الـ augmentation الأقوى ----------
augment = Sequential([
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.15),
    layers.RandomTranslation(0.1, 0.1),
    layers.RandomContrast(0.1),
])

def random_cutout(images, p=0.5, min_frac=0.1, max_frac=0.3):
    """بيغطي مربع عشوائي بلون رمادي لبعض الصور (قيم 0-255)"""
    b = tf.shape(images)[0]
    h, w = IMG_SIZE
    ch = tf.cast(tf.random.uniform([b], min_frac, max_frac) * h, tf.int32)
    cw = tf.cast(tf.random.uniform([b], min_frac, max_frac) * w, tf.int32)
    cy = tf.random.uniform([b], 0, h, dtype=tf.int32)
    cx = tf.random.uniform([b], 0, w, dtype=tf.int32)

    ys = tf.range(h)[None, :, None]
    xs = tf.range(w)[None, None, :]
    y1 = (cy - ch // 2)[:, None, None]
    y2 = (cy + ch // 2)[:, None, None]
    x1 = (cx - cw // 2)[:, None, None]
    x2 = (cx + cw // 2)[:, None, None]

    box = (ys >= y1) & (ys < y2) & (xs >= x1) & (xs < x2)
    apply = (tf.random.uniform([b]) < p)[:, None, None]
    box = tf.logical_and(box, apply)

    keep = tf.cast(tf.logical_not(box), images.dtype)[..., None]
    return images * keep + 127.5 * (1.0 - keep)

def prep_train(x, y):
    x = augment(x, training=True)
    x = random_cutout(x)
    x = preprocess_input(x)
    return x, y

def prep_eval(x, y):
    return preprocess_input(x), y

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.map(prep_train, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
val_ds   = val_ds.map(prep_eval, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
test_ds  = test_ds.map(prep_eval, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

# ---------- 3) النموذج (head أقوى شوي) ----------
base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
base_model.trainable = False

model = Sequential([
    tf.keras.Input(shape=(224, 224, 3)),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation="softmax"),
])

def compile_model(lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )

# ---------- 4) المرحلة 1: تدريب الـ head ----------
compile_model(2e-4)
cb1 = [
    EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    ModelCheckpoint("best_v2_phase1.keras", monitor="val_loss", save_best_only=True),
]
model.fit(train_ds, validation_data=val_ds, epochs=12,
          class_weight=class_weight, callbacks=cb1)

# ---------- 5) المرحلة 2: fine-tuning لآخر 60 طبقة ----------
base_model.trainable = True
for layer in base_model.layers[:-60]:
    layer.trainable = False
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

compile_model(3e-5)
cb2 = [
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7),
    ModelCheckpoint("best_v2_finetuned.keras", monitor="val_loss", save_best_only=True),
]
model.fit(train_ds, validation_data=val_ds, epochs=15,
          class_weight=class_weight, callbacks=cb2)

# ---------- 6) التقييم ----------
test_loss, test_acc = model.evaluate(test_ds)
print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}   (baseline: 0.7917)")

y_true = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in test_ds])
y_pred = np.argmax(model.predict(test_ds), axis=1)
print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

cm = confusion_matrix(y_true, y_pred)
print(cm)

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix v2 (rows = true, columns = predicted)")
plt.colorbar()
ticks = np.arange(num_classes)
plt.xticks(ticks, class_names, rotation=45)
plt.yticks(ticks, class_names)
for i in range(num_classes):
    for j in range(num_classes):
        plt.text(j, i, cm[i, j], ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("confusion_matrix_v2.png")
plt.close()

model.save("chest_xray_v2.keras")