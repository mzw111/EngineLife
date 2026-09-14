# NASA C-MAPSS — Remaining Useful Life Prediction

Predict remaining useful life (RUL) for turbofan engines using the NASA C-MAPSS **FD001** dataset.

I built this as a full regression pipeline: EDA, cleaning, rolling features, engine-wise validation, then Linear Regression / Random Forest / XGBoost with proper test evaluation.

## Problem

Given sensor readings over time for an engine, estimate how many cycles are left before failure.

Late predictions are worse in practice (you think you have more time than you do), so I report NASA’s asymmetric score along with MAE and RMSE — not just one metric.

Class imbalance doesn’t apply the way it does in classification; the risks here are leakage, metric choice, and early vs late RUL errors.

## Data

Source: [NASA C-MAPSS](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) (FD001 only)

- 100 training engines (run until failure)
- 100 test engines (stopped early; true RUL is in `RUL_FD001.txt`)
- Each row = one cycle for one engine: 3 settings + 21 sensors

```bash
python scripts/download_data.py
```

Files go to `data/raw/` (not committed).

## Methodology

**Cleaning.** No missing values on FD001. Several sensors/settings are constant under the single operating condition, so I dropped them: `setting_3`, `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19`.

**Target.** RUL = max cycle − current cycle. For training I capped RUL at 125 (common in C-MAPSS papers) so early healthy cycles don’t dominate. Test scores use the real uncapped labels.

**Features.** For each useful sensor/setting I add a causal 5-cycle rolling mean, std, and slope. Nothing from the future leaks in. That gives 68 features total.

**Split.** Engines stay together. 80/20 train/val by `unit_id`, then the official NASA test set once at the end (predict on the last observed cycle of each test engine). Hyperparameter search uses GroupKFold on train engines only.

**Models.** Linear Regression (scaled) as baseline, then Random Forest and XGBoost with randomized search.

**Why this matters.** If you shuffle rows instead of engines, validation looks great and it’s wrong. Same issue if the scaler sees validation data.

More notes on choices: [docs/DECISIONS.md](docs/DECISIONS.md).  
Full step-by-step guide for client handoff: [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md).

## Results

Validation (held-out training engines):

| Model | MAE | RMSE | NASA score |
|-------|-----|------|------------|
| Linear Regression | 15.86 | 19.77 | 26387 |
| Random Forest | 11.89 | 16.33 | 28845 |
| XGBoost | 11.44 | 16.04 | 29334 |

Official FD001 test:

| Model | MAE | RMSE | NASA score |
|-------|-----|------|------------|
| Linear Regression | 17.64 | 22.01 | 1414 |
| Random Forest | 13.38 | 18.13 | 797 |
| XGBoost | 13.43 | 18.46 | 881 |

RF did best on test RMSE and NASA score. XGB was close; both beat linear by a decent margin.

![comparison](reports/figures/model_comparison.png)

**Error check (RF):** average error is about +3.6 cycles (slightly late). ~65% of test engines were over-predicted. Biggest misses were engines 79, 27, 18, 93, 37 — details in `reports/per_engine_errors.csv`. Harder when true RUL is still high and the degradation signal is weak.

![pred vs actual](reports/figures/randomforest_pred_vs_actual.png)

Feature importance mostly lands on rolling means of sensors like 4, 11, 15 (see `reports/figures/rf_importance.png`).

## Conclusions

Tree models clearly help here. Keeping engines isolated in the split was non-negotiable. MAE/RMSE alone hide the late-prediction issue, so the NASA score is useful.

I only used FD001 and classical models. Extending to FD002–FD004 or trying an LSTM would be the obvious follow-up if I continue this.

## Setup and installation

You need **Python 3.10 or 3.11** (recommended). Python 3.12 often works; **Python 3.13+ may fail** on `xgboost` because pre-built wheels are not always available yet.

You also need:
- **Internet** (first run — to install packages and download NASA data)
- **~500 MB disk space** (venv + data + reports)
- **Git** (optional — only if cloning the repo)

Full explanation of the project: [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md)

---

### 1. Get the project

**Option A — Git clone**
```bash
git clone <your-repo-url>
cd ml-project
```

**Option B — Download ZIP**  
Extract the folder and open a terminal inside it.

---

### 2. Ubuntu / Linux setup

#### 2a. Install Python (if not already installed)

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git
python3 --version
```

You should see `Python 3.10.x` or `Python 3.11.x`. If your default `python3` is 3.13+, install 3.11 explicitly:

```bash
sudo apt install -y python3.11 python3.11-venv python3.11-pip
```

Then use `python3.11` instead of `python3` in the steps below.

#### 2b. Create a virtual environment

From the project root (`ml-project/`):

```bash
cd ml-project
python3 -m venv .venv
```

#### 2c. Activate the virtual environment

```bash
source .venv/bin/activate
```

Your prompt should show `(.venv)`. You must activate this **every time** you open a new terminal before running project commands.

#### 2d. Upgrade pip and install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Verify core packages:

```bash
python -c "import sklearn, xgboost, pandas, numpy, matplotlib, seaborn, joblib; print('All dependencies OK')"
```

#### 2e. Download NASA data

```bash
python scripts/download_data.py
```

This downloads `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` into `data/raw/`.

#### 2f. Run the full pipeline

```bash
python scripts/train_eval.py
```

Takes about **2–5 minutes** on a normal CPU. Outputs go to `reports/` (metrics, CSVs, plots).

#### 2g. Verify everything passed (optional)

```bash
python scripts/verify_acceptance.py
```

Expected: `All acceptance checks passed.`

#### 2h. Run notebooks (optional)

```bash
pip install jupyter
jupyter notebook notebooks/
```

Open `01_eda.ipynb` first, then `02_modeling_error_analysis.ipynb` (run `train_eval.py` before the second one).

#### 2i. Deactivate venv when done

```bash
deactivate
```

---

### 3. Windows setup

Works on **Windows 10/11** with Command Prompt, PowerShell, or Windows Terminal.

#### 3a. Install Python

1. Download **Python 3.10 or 3.11** from [python.org/downloads](https://www.python.org/downloads/)
2. Run the installer
3. **Check “Add python.exe to PATH”** on the first screen
4. Choose “Install Now” (or Custom install with “pip” and “venv” enabled)

Verify in a new terminal:

**Command Prompt or PowerShell:**
```cmd
python --version
pip --version
```

You should see `Python 3.10.x` or `Python 3.11.x`.

#### 3b. Open terminal in project folder

**PowerShell:**
```powershell
cd C:\path\to\ml-project
```

**Command Prompt:**
```cmd
cd C:\path\to\ml-project
```

#### 3c. Create a virtual environment

**PowerShell or CMD:**
```cmd
python -m venv .venv
```

#### 3d. Activate the virtual environment

**PowerShell:**
```powershell
.\.venv\Scripts\Activate.ps1
```

If you get an execution policy error:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.\.venv\Scripts\Activate.ps1
```

**Command Prompt:**
```cmd
.venv\Scripts\activate.bat
```

Prompt should show `(.venv)`.

#### 3e. Upgrade pip and install dependencies

**PowerShell or CMD:**
```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Verify:
```cmd
python -c "import sklearn, xgboost, pandas, numpy, matplotlib, seaborn, joblib; print('All dependencies OK')"
```

#### 3f. Download NASA data

```cmd
python scripts\download_data.py
```

#### 3g. Run the full pipeline

```cmd
python scripts\train_eval.py
```

Outputs appear in `reports\`.

#### 3h. Verify (optional)

```cmd
python scripts\verify_acceptance.py
```

#### 3i. Run notebooks (optional)

```cmd
pip install jupyter
jupyter notebook notebooks\
```

#### 3j. Deactivate venv

```cmd
deactivate
```

---

### 4. What each command does

| Command | Purpose |
|---------|---------|
| `python -m venv .venv` | Creates an isolated Python environment (avoids package conflicts) |
| `pip install -r requirements.txt` | Installs numpy, pandas, scikit-learn, xgboost, matplotlib, seaborn, jupyter, etc. |
| `python scripts/download_data.py` | Downloads NASA C-MAPSS FD001 files into `data/raw/` |
| `python scripts/train_eval.py` | Runs the full ML pipeline: clean → features → train → evaluate → save reports |
| `python scripts/verify_acceptance.py` | Checks that all client requirements and outputs are present |

---

### 5. Expected outputs after `train_eval.py`

| Location | What you get |
|----------|--------------|
| `reports/metrics.json` | All model scores (MAE, RMSE, NASA score) |
| `reports/per_engine_errors.csv` | Per-engine prediction errors |
| `reports/rf_feature_importance.csv` | Random Forest feature rankings |
| `reports/xgb_feature_importance.csv` | XGBoost feature rankings |
| `reports/figures/*.png` | Comparison charts, residuals, pred vs actual, importance plots |
| `reports/artifacts/` | Saved models (created locally, not committed to git) |

---

### 6. Troubleshooting

**`No matching distribution found for xgboost`**
- Your Python version is too new. Use **Python 3.10 or 3.11**.
- Create a fresh venv with the correct Python: `python3.11 -m venv .venv`

**`ModuleNotFoundError: No module named 'sklearn'`**
- Virtual environment not activated, or install failed.
- Run: `source .venv/bin/activate` (Linux) or `.venv\Scripts\activate` (Windows), then `pip install -r requirements.txt`

**`Could not download FD001`**
- Check internet connection.
- Manually download [NASA CMAPSSData.zip](https://data.nasa.gov/docs/legacy/CMAPSSData.zip), extract, and copy `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` into `data/raw/`

**`pip install` conflicts / ResolutionImpossible**
- Delete `.venv` and start fresh:
  ```bash
  rm -rf .venv          # Linux
  rmdir /s .venv        # Windows CMD
  python -m venv .venv
  # activate, then:
  pip install --upgrade pip
  pip install -r requirements.txt
  ```

**Notebooks show missing figures**
- Run `python scripts/train_eval.py` first — notebook 02 reads from `reports/`

**Training is slow**
- Normal on CPU. RF/XGB tuning takes a few minutes. Close other heavy apps if needed.

**Windows: `python` not found**
- Reinstall Python with “Add to PATH” checked, or use `py -3.11` instead of `python`

---

### 7. Project layout

```
ml-project/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── docs/
│   ├── PROJECT_GUIDE.md      # Full client handoff guide
│   └── DECISIONS.md          # Why each modeling choice was made
├── data/raw/                 # Downloaded FD001 (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_modeling_error_analysis.ipynb
├── scripts/
│   ├── download_data.py
│   ├── train_eval.py
│   └── verify_acceptance.py
├── src/cmapss/               # Pipeline source code
└── reports/                  # Generated metrics, CSVs, figures
```

---

C-MAPSS data is from NASA/PCoE. This repo is an independent ML pipeline built on the public dataset.
