import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

model = tf.keras.models.load_model("chest_xray_final.keras")
class_names = ["BACTERIA", "NORMAL", "VIRUS"]
test_root = r"C:\Users\xayn\Desktop\chest-Xrays\data_3class\test"

# ---------- 1) تحميل كل صور test ----------
paths, labels = [], []
for ci, cname in enumerate(class_names):
    folder = os.path.join(test_root, cname)
    for f in sorted(os.listdir(folder)):
        paths.append(os.path.join(folder, f))
        labels.append(ci)
labels = np.array(labels)

imgs = np.array([
    tf.keras.utils.img_to_array(
        tf.keras.utils.load_img(p, target_size=(224, 224))
    ).astype("uint8")
    for p in paths
])

# ---------- 2) دوال التغطية ----------
# بعد preprocess_input القيمة 0 تعني رمادي متوسط
def mask_bottom(b):
    b = b.copy()
    b[:, 160:, 48:176, :] = 0     # أسفل المنتصف
    return b

def mask_top(b):
    b = b.copy()
    b[:, :64, 48:176, :] = 0      # أعلى المنتصف (منطقة مقارنة)
    return b

def predict(masker=None):
    out = []
    for i in range(0, len(imgs), 32):
        batch = preprocess_input(imgs[i:i + 32].astype("float32"))
        if masker is not None:
            batch = masker(batch)
        out.append(model.predict(batch, verbose=0).argmax(axis=1))
    return np.concatenate(out)

# ---------- 3) التشغيل والتقرير ----------
results = {
    "original": predict(),
    "bottom masked": predict(mask_bottom),
    "top masked (control)": predict(mask_top),
}

for name, pred in results.items():
    print(f"\n{name} | overall accuracy: {(pred == labels).mean():.3f}")
    for ci, cname in enumerate(class_names):
        m = labels == ci
        recall = (pred[m] == ci).mean()
        dist = np.bincount(pred[m], minlength=3)
        print(f"  {cname:9s} recall={recall:.3f}  predicted as {dict(zip(class_names, dist))}")

# ---------- 4) صورة توضّح أماكن التغطية ----------
i = int(np.where(labels == 1)[0][0])
fig, ax = plt.subplots(figsize=(4, 4))
ax.imshow(imgs[i])
ax.add_patch(patches.Rectangle((48, 160), 128, 64, fill=False, edgecolor="red", linewidth=2, label="bottom"))
ax.add_patch(patches.Rectangle((48, 0), 128, 64, fill=False, edgecolor="yellow", linewidth=2, label="top (control)"))
ax.legend(loc="lower right", fontsize=7)
ax.axis("off")
plt.savefig("mask_regions.png", dpi=150)
plt.show()