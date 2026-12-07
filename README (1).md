# Pediatric Chest X-ray Classification: Normal vs Bacterial vs Viral Pneumonia

A transfer-learning project (MobileNetV2, TensorFlow/Keras) that classifies pediatric chest X-rays into **three** classes: `NORMAL`, `BACTERIA`, `VIRUS`.

> **Educational project only.** This is not a medical device and must not be used for diagnosis. See [Limitations](#limitations).

Author: Zain Alabdeen Jalloud (Biomedical Engineering graduate, 2025)

---

## Highlights

- Re-labelled the public 2-class dataset (Normal / Pneumonia) into **3 classes** using the file names.
- Built a **patient-level** train/validation split to avoid leakage, because the original validation folder has only 16 images.
- Trained on a **CPU only** (no GPU), two-stage transfer learning (frozen base, then partial fine-tuning).
- Went beyond accuracy: per-class metrics, confusion matrices, **Grad-CAM**, and an **occlusion test** to check what the model relies on.

| Model | Test accuracy | Macro F1 |
|---|---|---|
| v1 (baseline) | 0.792 | 0.780 |
| v2 (stronger augmentation + deeper fine-tuning) | **0.821** | **0.800** |

---

## Dataset

- **Original dataset:** [Chest X-Ray Images (Pneumonia) on Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (uploaded by Paul Mooney). It is based on Kermany et al., 2018, *Cell* 172(5):1122-1131, pediatric patients aged 1 to 5 years from Guangzhou Women and Children's Medical Center. Check the dataset page for its license and citation terms.
- The original labels are `NORMAL` and `PNEUMONIA`. In the `PNEUMONIA` folder, file names contain `bacteria` or `virus`, which I used to create the 3-class labels.
- **The original dataset and my re-split version are not included** in this repository. Download the original from the link above and run `prepare_data.py` to regenerate the 3-class split (`data_3class/`) exactly as used here (fixed random seed).

### Splits used in this project

| Split | NORMAL | BACTERIA | VIRUS | Total |
|---|---|---|---|---|
| Train | 1149 | 2145 | 1139 | 4433 |
| Validation | 200 | 393 | 206 | 799 |
| Test (original, untouched) | 234 | 242 | 148 | 624 |

- Original `train` and `val` folders were **merged**, then split ~85% / 15% **by patient ID** (parsed from the file name) so that images of the same child never appear in both train and validation.
- The original `test` folder was kept as is and used **once** at the end of each experiment.
- Class imbalance is handled with `class_weight` (BACTERIA ≈ 0.69, NORMAL ≈ 1.29, VIRUS ≈ 1.30).

---

## Method

### Model (both versions)
`MobileNetV2 (ImageNet, include_top=False)` → `GlobalAveragePooling2D` → `Dense(ReLU)` → `Dropout` → `Dense(3, softmax)`

- Input: 224×224 RGB, `preprocess_input` (values in [-1, 1]).
- Loss: categorical cross-entropy with label smoothing 0.1. Optimizer: Adam.
- Callbacks: `EarlyStopping` (val loss, restore best weights), `ReduceLROnPlateau`, `ModelCheckpoint`.
- BatchNorm layers are kept frozen during fine-tuning.

### v1 (baseline)
- Head: `Dense(64)`, `Dropout(0.4)`.
- Augmentation: small rotation, zoom, contrast (no horizontal flip, since the heart position matters in chest X-rays).
- Stage 1: train the head (lr 2e-4). Stage 2: unfreeze the last **30** layers (lr 1e-5).

### v2 (improvement round)
- Head: `Dense(128)`, `Dropout(0.3)`.
- Stronger augmentation: rotation 0.05, zoom 0.15, **translation 0.1**, contrast 0.1, plus **random cutout** (gray box, 10–30% of the image side, applied to 50% of images).
- Stage 1: train the head (lr 2e-4, up to 12 epochs). Stage 2: unfreeze the last **60** layers (lr 3e-5).

---

## Results (test set, 624 images)

### v1 (baseline), accuracy 0.792

| Class | Precision | Recall | F1 |
|---|---|---|---|
| BACTERIA | 0.880 | 0.909 | 0.894 |
| NORMAL | 0.962 | 0.650 | 0.776 |
| VIRUS | 0.565 | 0.824 | 0.670 |

Confusion matrix (rows = true, columns = predicted: BACTERIA, NORMAL, VIRUS):

```
[[220   6  16]
 [  4 152  78]
 [ 26   0 122]]
```

![v1 confusion matrix](images/confusion_matrix.png)

### v2, accuracy 0.821

| Class | Precision | Recall | F1 |
|---|---|---|---|
| BACTERIA | 0.757 | 0.979 | 0.854 |
| NORMAL | 0.979 | 0.782 | 0.869 |
| VIRUS | 0.742 | 0.622 | 0.676 |

```
[[237   4   1]
 [ 20 183  31]
 [ 56   0  92]]
```

![v2 confusion matrix](images/confusion_matrix_v2.png)

### Training curves (v2)

Curves were plotted from the training log. Training loss includes augmentation, label smoothing and class weights, so it is not directly comparable to validation loss.

![v2 training curves](images/training_curves_v2.png)

### What changed between v1 and v2
- Healthy images wrongly labelled `VIRUS` dropped from **78 to 31**.
- Viral cases wrongly labelled `BACTERIA` rose from **26 to 56**.
- Detecting *any* pneumonia (vs normal) stayed very high: 384/390 (v1) and 386/390 (v2) pneumonia images were not called normal.
- Macro recall was identical (0.794), so part of the accuracy gain comes from where the errors moved, not from a uniform improvement. Each model was trained once, so some of the 2.9-point difference may be run-to-run variation.
- Telling **bacterial from viral** pneumonia is the hardest part for both models.

---

## Model analysis

### Grad-CAM (v1)
Grad-CAM heat maps on `NORMAL` test images (top row: wrongly predicted as `VIRUS`, bottom row: correctly predicted).

![Grad-CAM](images/gradcam_normal.png)

- Wrong predictions mostly focused on lung fields and the central heart/mediastinum area, with no strong focus on the "R" markers or corner text.
- Correct `NORMAL` predictions often focused on the lower-center area (diaphragm / upper abdomen), partly outside the lungs. Grad-CAM is coarse (7×7 feature map), so this is a hint, not proof.

### Occlusion test (v1)
Gray boxes were placed over regions of every test image and the predictions re-computed.

| Condition | Accuracy | NORMAL recall |
|---|---|---|
| Original | 0.792 | 0.650 |
| Bottom-center masked | 0.739 | 0.573 |
| Top-center masked (control) | 0.808 | 0.722 |

- Masking the bottom hurt **all** classes (it contains the lung bases), so there was no clear sign of a NORMAL-only "abdomen shortcut".
- Masking the top-center region **improved** NORMAL recall, suggesting the model is sensitive to framing (neck, shoulders, zoom, position). This motivated the translation, zoom and cutout augmentations in v2.
- The same occlusion test has not yet been repeated on v2.

---

## Limitations

- Pediatric patients only, from a **single source**. No external validation, so results do not generalize to adults or other hospitals.
- Patient IDs for `NORMAL` images are **approximated** from file names, so a small amount of leakage between train and validation is possible.
- Single training run per model, no multiple seeds, no confidence intervals. Hyperparameters were not searched systematically.
- The test set of this dataset is known to be harder than its validation data, and its class mix differs from train.
- Trained on CPU, which limited the model size and the number of experiments.
- Grad-CAM and occlusion give indications about what the model uses, not proof of what it understands.

## Possible next steps
- Repeat the occlusion test on v2 and run Grad-CAM on `BACTERIA` and `VIRUS` images.
- Average the probabilities of v1 and v2 (ensemble) and evaluate on validation first.
- Try a larger backbone (e.g. DenseNet121 or EfficientNetB0) with a GPU.
- Repeat training with several seeds and report mean ± standard deviation.

---

## How to run

Requirements: Python 3.10, TensorFlow 2.x, scikit-learn, matplotlib, numpy.

```bash
pip install tensorflow scikit-learn matplotlib numpy
```

1. Download the original dataset from the [Kaggle link](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), unzip it, and edit the paths at the top of each script.
2. `python prepare_data.py` builds the 3-class folders `data_3class/{train,val,test}/{NORMAL,BACTERIA,VIRUS}` (patient-level split).
3. `python train_v2.py` trains and evaluates the improved model (v2) and saves the confusion matrix and the model.

The v1 baseline, the Grad-CAM and the occlusion scripts are not included in this repository. Their results are reported above for comparison.

## Repository structure

```
.
├── README.md
├── .gitignore
├── prepare_data.py
├── train_v2.py
└── images/
    ├── confusion_matrix.png
    ├── confusion_matrix_v2.png
    ├── gradcam_normal.png
    └── training_curves_v2.png
```

## Disclaimer
This project is for learning and portfolio purposes. It is not validated for clinical use.
