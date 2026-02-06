# 💤 Sleep Disease Detection

University project developed during the **first year** of the Artificial Intelligence program.  
This repository applies **machine learning** to detect potential **sleep-related diseases** from physiological / health data.

> Notebook and report are intentionally not included: this repo contains a clean, reproducible **Python scripts** workflow.

---

## 📂 Repository contents (what should be in this repo)

This repo is meant to contain only code and configuration (no dataset, no notebook, no report).

Recommended structure:

sleep-disease-detection/
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ data/                 # dataset goes here locally (NOT committed)
│  └─ .gitkeep
├─ models/               # auto-generated artifacts (NOT committed)
│  └─ .gitkeep
├─ outputs/              # auto-generated artifacts (NOT committed)
│  └─ .gitkeep
└─ src/
├─ init.py
├─ config.py
├─ data_prep.py
├─ pipeline.py
├─ model_selection.py
├─ refine.py
├─ train.py
├─ evaluate.py
└─ utils.py

---

## 📘 Overview

End-to-end supervised classification workflow:

- **Preprocessing**:
  - drop `Person ID`
  - missing values in `Sleep Disorder` → `"None"`
  - split `Blood Pressure` ("120/80") into `Systolic` and `Diastolic`
  - label mapping: `0=None`, `1=Insomnia`, `2=Sleep Apnea`
- **Model selection** (CV) + **refinement** (grid search on best model)
- **Evaluation**: accuracy/precision/recall/F1 + confusion matrix plot

---

## 🧠 Technologies Used

- Python 3.x
- NumPy, Pandas
- Scikit-learn
- Matplotlib, Seaborn
- Joblib

---

## ✅ What you must put locally (NOT in git)

### Dataset
Put the CSV in `data/` (example filename):
```bash
data/sleep.csv
```

The dataset is not included in this repository.


## ⚙️ Setup (create venv + install dependencies)

python -m venv .venv
source .venv/bin/activate    # macOS/Linux
.venv\Scripts\activate       # Windows

pip install -r requirements.txt


---

## 🚀 Quickstart (train + evaluate)

python -m src.train --data data/sleep.csv
python -m src.evaluate --data data/sleep.csv --model models/best_model.joblib


---

## ▶️ How to run (detailed)

1) Train (model selection + refinement)

python -m src.train --data data/sleep.csv

2) Evaluate (metrics + confusion matrix)

python -m src.evaluate --data data/sleep.csv --model models/best_model.joblib


---

## 📦 Outputs (auto-generated)

models/ (created by training)
	•	models/best_model.joblib — trained sklearn Pipeline
	•	models/metadata.json — winning model + best params + split info

outputs/ (created by training/evaluation)
	•	outputs/model_selection.csv — CV results table
	•	outputs/eval_metrics.json — classification report + confusion matrix (JSON)
	•	outputs/confusion_matrix.png — confusion matrix plot

---

## 🧾 Notes
	•	If your CSV filename is different, change the --data path accordingly.
	•	This project is script-based for reproducibility and easier execution outside notebooks.

---

## 🎓 Academic Context

Developed as part of the Artificial Intelligence Bachelor’s Degree (1st year) to practice:
	•	data preprocessing
	•	feature engineering
	•	supervised ML model building
	•	evaluation and interpretation of metrics

