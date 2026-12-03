# ShopSmart E-Commerce Purchase Prediction (Supervised ML)

Predicts whether an online store visitor will complete a purchase (`Revenue`) based on session browsing behaviour, using a **pruned Decision Tree Classifier** evaluated by **F1 score** (benchmark: `>= 0.55`).

## Results Summary

- **Dataset:** `data/online_shoppers_intention.csv` (`12,330` raw sessions -> `12,205` unique sessions after removing `125` exact duplicates; `0` missing values)
- **Baseline Decision Tree (Unpruned):** Train F1 = `1.0000`, Test F1 = `0.5501`, Depth = `26`, Leaves = `809`
- **Pruned Decision Tree** (`ccp_alpha≈0.000593`, `max_depth=6`, `min_samples_leaf=30`):
  - **5-Fold CV F1:** `0.6552`
  - **Test F1:** `0.6571` (**Benchmark >= 0.55 PASSED**)
  - **Test Precision / Recall / Accuracy / ROC-AUC:** `0.7233` / `0.6021` / `0.9017` / `0.9075`
  - **Tree Size:** Depth = `6`, Leaves = `15`

## Project Structure

- `data/online_shoppers_intention.csv` — ShopSmart session dataset (18 columns)
- `train.py` — End-to-end preprocessing, baseline & pruned Decision Tree training (`GridSearchCV` + `ccp_alpha`), and artifact export
- `shopsmart_model.ipynb` — Exploratory Data Analysis (EDA), visualizations, pruning analysis, and evaluation notebook
- `run_project.bat` — Windows one-click launcher (automatically sets up `.venv` if missing and runs `train.py`)
- `requirements.txt` — Python dependencies (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `ipykernel`)
- `outputs/` — Saved trained pipeline (`shopsmart_pruned_dt.joblib`), `metrics.json`, and diagnostic charts

## Setup & Usage

### Windows (One-Click)
Double-click `run_project.bat` (automatically creates `.venv` and installs `requirements.txt` on first run, then executes `train.py`).

### Manual Setup (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
```

### Manual Setup (macOS / Linux)
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python train.py
```
