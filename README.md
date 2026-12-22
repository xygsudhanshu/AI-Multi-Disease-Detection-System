# Multi-Disease Detection System

7th semester project. A Streamlit web app that predicts diseases from medical data.
The main module is **PulmoAI: lung cancer detection from CT scans using deep learning (ResNet50, transfer learning)**.
Other disease modules (tabular data, classical ML) are added by the team.

> Educational project only. Not a medical device and not a replacement for a doctor.

## Modules

| Module | Data type | Method | Status | Owner |
|---|---|---|---|---|
| PulmoAI: Lung cancer (Normal / Benign / Malignant) | CT images | ResNet50 transfer learning + Grad-CAM | Done | |
| Diabetes risk (CDC BRFSS survey) | Tabular, 229k rows | XGBoost | Done | |
| Heart disease | Tabular | ML (to decide) | Pending | |
| Kidney disease | Tabular | ML (to decide) | Pending | |

## Folder structure

```
.
├── app.py                    # Streamlit app
├── resnet50_model.keras      # trained lung model
├── diabetes_xgb.json         # trained diabetes model
├── diabetes_meta.json        # diabetes threshold + feature order
├── requirements.txt
└── README.md
```

New modules: save your trained model file next to `app.py`, then connect it in `app.py`.

## Run locally

```
git clone <repo-url>
cd <repo-folder>
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## PulmoAI (lung cancer module): summary

- Dataset: IQ-OTH/NCCD (1097 CT images, 3 classes: Normal 416, Benign 120, Malignant 561)
- Split: 70% train, 15% validation, 15% test (fixed, seed 42)
- Models compared: ResNet50, DenseNet121, EfficientNetB0 (all with ImageNet weights, class weights, augmentation, fine-tuning of last 60 layers)

| Model | Accuracy | Malignant recall | Normal recall | Benign recall |
|---|---|---|---|---|
| ResNet50 (final) | 0.88 | 0.86 | 0.93 | 0.73 |
| DenseNet121 | 0.79 | 0.86 | 0.69 | 0.82 |
| EfficientNetB0 | 0.74 | 0.73 | 0.79 | 0.55 |

Results are from a single run on a small test set (165 images, only 11 Benign), so small differences are not conclusive.

## Diabetes module: summary

- Dataset: CDC Diabetes Health Indicators (BRFSS 2015), 253,680 rows, 21 features. 24,206 duplicate rows removed (229,474 left).
- Target: diabetes or pre-diabetes (1) vs none (0); 15.3% positive.
- Split: 80/20 stratified (seed 42), test set 45,895 rows used once at the end.
- Models compared with 3-fold CV on training data: Logistic Regression, Random Forest, XGBoost (all class-weighted).

| Model (CV) | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.754 | 0.320 | 0.449 | 0.807 |
| Random Forest | 0.614 | 0.374 | 0.464 | 0.808 |
| XGBoost (final) | 0.771 | 0.318 | 0.450 | 0.812 |

Final test result (threshold 0.5, chosen by CV on training data): ROC-AUC 0.817, recall 0.78, precision 0.32, accuracy 0.71.
Limitations: self-reported US survey data, no blood test values, screening only, label includes pre-diabetes.

## PulmoAI: limitations

### Known limitations

- Small dataset; Benign class is under-represented.
- 13 of 93 Malignant test images were predicted as Normal.
- Several CT slices can come from the same patient, so train/test may overlap by patient (accuracy can be optimistic).
- The model knows only 3 classes. Other conditions (pneumonia, COVID-19) can be predicted as Malignant with high confidence. The app shows "Not one of the 3 classes" below 60% confidence, which is a safeguard, not a detector.
- Grad-CAM sometimes highlights areas outside the lungs.

### Future work

- Add an "Other" class (pneumonia / COVID CT) to handle unseen conditions
- Lung segmentation before classification
- Patient-wise train/test split
- Evaluate on an external dataset

## Team workflow (Git)

1. Always pull before starting: `git pull`
2. Work on your own branch: `git checkout -b feature/<module-name>`
3. Commit small and often: `git add .` then `git commit -m "message"`
4. Push your branch: `git push -u origin feature/<module-name>`
5. Open a Pull Request on GitHub; merge into `main` after a teammate checks it

Do not edit the same file at the same time on `main`. Each person owns their module.