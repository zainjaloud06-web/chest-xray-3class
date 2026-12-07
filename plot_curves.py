import os
import matplotlib.pyplot as plt

# Values copied from the training log of train_v2.py
# Stage 1: epochs 1-12, Stage 2 (fine-tuning): epochs 13-20
loss = [0.9042, 0.7700, 0.7343, 0.7208, 0.7180, 0.7029, 0.6987, 0.6908, 0.6870, 0.6794, 0.6717, 0.6695,
        0.6931, 0.6790, 0.6625, 0.6437, 0.6341, 0.6246, 0.6072, 0.6025]
acc = [0.5847, 0.6912, 0.7074, 0.7246, 0.7309, 0.7365, 0.7419, 0.7557, 0.7616, 0.7613, 0.7654, 0.7674,
       0.7510, 0.7550, 0.7616, 0.7841, 0.7889, 0.8006, 0.8040, 0.8101]
val_loss = [0.7583, 0.7485, 0.7503, 0.7407, 0.7339, 0.7743, 0.7435, 0.7358, 0.6974, 0.7164, 0.7364, 0.7271,
            0.7229, 0.6718, 0.6370, 0.6486, 0.6903, 0.6506, 0.6415, 0.6559]
val_acc = [0.7134, 0.6959, 0.6946, 0.7146, 0.7121, 0.6633, 0.7109, 0.7184, 0.7597, 0.7397, 0.7121, 0.7297,
           0.7660, 0.7797, 0.7872, 0.7922, 0.7760, 0.7822, 0.7922, 0.7785]

epochs = range(1, len(loss) + 1)

os.makedirs("images", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for ax, train, val, title in [
    (axes[0], acc, val_acc, "Accuracy"),
    (axes[1], loss, val_loss, "Loss"),
]:
    ax.plot(epochs, train, label="train")
    ax.plot(epochs, val, label="validation")
    ax.axvline(12.5, color="gray", linestyle="--", label="start fine-tuning")
    ax.axvline(15, color="green", linestyle=":", label="best epoch (restored)")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.legend()

plt.tight_layout()

# Folder where this script is located (the project folder)
project_dir = os.path.dirname(os.path.abspath(__file__))
images_dir = os.path.join(project_dir, "images")
os.makedirs(images_dir, exist_ok=True)

plt.savefig(os.path.join(project_dir, "training_curves_v2.png"), dpi=150)
plt.savefig(os.path.join(images_dir, "training_curves_v2.png"), dpi=150)
plt.show()