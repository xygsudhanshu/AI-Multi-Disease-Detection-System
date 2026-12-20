# PulmoAI: AI-based Multi-Disease Detection

7th semester project. A Streamlit web app that predicts diseases from medical data.
The main module is **lung cancer detection from CT scans using deep learning (ResNet50, transfer learning)**.
Other disease modules (tabular data, classical ML) are added by the team.

> Educational project only. Not a medical device and not a replacement for a doctor.

## Modules

| Module | Data type | Method | Status | Owner |
|---|---|---|---|---|
| Lung cancer (Normal / Benign / Malignant) | CT images | ResNet50 transfer learning + Grad-CAM | Done | |
| Diabetes | Tabular | ML (to decide) | Pending | |
| Heart disease | Tabular | ML (to decide) | Pending | |
| Kidney disease | Tabular | ML (to decide) | Pending | |

## Folder structure

```
.
├── app.py                    # Streamlit app
├── resnet50_model.keras      # trained lung model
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

## Lung cancer module: summary

- Dataset: IQ-OTH/NCCD (1097 CT images, 3 classes: Normal 416, Benign 120, Malignant 561)
- Split: 70% train, 15% validation, 15% test (fixed, seed 42)
- Models compared: ResNet50, DenseNet121, EfficientNetB0 (all with ImageNet weights, class weights, augmentation, fine-tuning of last 60 layers)

| Model | Accuracy | Malignant recall | Normal recall | Benign recall |
|---|---|---|---|---|
| ResNet50 (final) | 0.88 | 0.86 | 0.93 | 0.73 |
| DenseNet121 | 0.79 | 0.86 | 0.69 | 0.82 |
| EfficientNetB0 | 0.74 | 0.73 | 0.79 | 0.55 |

Results are from a single run on a small test set (165 images, only 11 Benign), so small differences are not conclusive.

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