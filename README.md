# NASA C-MAPSS FD001 — Remaining Useful Life Prediction

An end-to-end, reproducible regression project for estimating turbofan engine
Remaining Useful Life (RUL) from sensor histories. It includes data-backed EDA,
causal rolling features, engine-grouped validation, three classical models,
error analysis, SHAP explanations, and an assumption-driven maintenance budget
simulation.

## Problem

Given sensor readings through an engine's current cycle, estimate cycles
remaining before failure. Overpredicting RUL can delay maintenance, so evaluation
includes the NASA asymmetric score in addition to MAE and RMSE. Predictions are
decision support, not guarantees of failure time.

## Dataset

Source: [NASA C-MAPSS](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data),
FD001 subset. Each row represents one engine-cycle with 3 operating settings and
21 sensor values.

- Training: 20,631 rows, 100 run-to-failure engines.
- Test: 13,096 rows, 100 partial trajectories.
- `RUL_FD001.txt`: true remaining cycles at each test engine's last observed cycle.
- Downloaded files remain local under `data/raw/` and are not committed.

## Methodology

- **Cleaning:** no missing or duplicate values were observed in the downloaded
  train/test files. Seven constant columns are removed using training features:
  `setting_3`, `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`,
  and `sensor_19`.
- **Target:** each training engine's RUL is its own last cycle minus current
  cycle. Training target is capped at 125; official test RUL remains uncapped.
- **Feature comparison:** 17 original settings/sensors versus 68 inputs after
  adding per-engine 5-cycle rolling mean, standard deviation, and slope.
  Windows include the current reading and historical readings only.
- **Validation:** split by engine ID (80 train / 20 validation). RF/XGBoost use
  3-fold GroupKFold tuning on training engines. The scaler is inside the linear
  model pipeline. The selected candidate is refit before one final test
  evaluation at the last observed cycle per engine.
- **Models:** scaled Linear Regression baseline, Random Forest Regressor, and
  XGBoost Regressor.

Detailed guides: [EDA and features](docs/EDA_AND_FEATURES.md),
[validation/leakage](docs/VALIDATION_AND_LEAKAGE.md),
[code walkthrough](docs/CODE_WALKTHROUGH.md), and
[project presentation](docs/PROJECT_PRESENTATION.md).

## Results

All six candidates use the same held-out 20-engine validation set. The declared
selection rule uses mean rank across NASA score, late-prediction percentage,
MAE, and RMSE; Random Forest with rolling features ranked first (1.25).

| Candidate | MAE | RMSE | NASA score | Late predictions |
|---|---:|---:|---:|---:|
| Linear Regression, original features | 16.48 | 20.41 | 28,907.44 | 55.1% |
| Random Forest, original features | 12.34 | 16.83 | 29,911.95 | 40.3% |
| XGBoost, original features | 12.11 | 16.76 | 31,363.64 | 40.5% |
| Linear Regression, rolling features | 15.86 | 19.77 | 26,386.78 | 54.0% |
| **Random Forest, rolling features** | **11.48** | **16.04** | **28,003.01** | **38.5%** |
| XGBoost, rolling features | 11.61 | 16.19 | 29,581.20 | 38.8% |

The selected model's official test result is **MAE 12.98 cycles, RMSE 18.15,
NASA score 927.89**. Mean signed error is +3.18 cycles and 61% of predictions
overpredicted actual RUL. Errors are especially optimistic in the 21–100-cycle
true-RUL ranges. See [deep error analysis](docs/ERROR_ANALYSIS.md); do not use
the test results to retune this same model.

![Validation feature/model comparison](reports/figures/validation_feature_model_comparison.png)

![Selected-model predicted versus actual](reports/figures/selected_pred_vs_actual.png)

## Business extension

The maintenance framework maps predicted RUL to configurable urgent/high/planned/
monitor tiers and simulates whole-engine allocations under configurable service
cost and budgets. Default thresholds are 20/50/100 cycles; default service cost
is an illustrative $1,000 per engine. On the 100 test engines, budgets of
$1k/$3k/$5k/$10k allocate 1/3/5/10 engines and capture 1/3/5/10 of the 16
engines with test truth <=20 cycles. This is retrospective risk capture under
assumptions, **not avoided failures or financial savings**.

## Reproduce

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/eda.py
python scripts/run_experiment.py
python scripts/explain_model.py
python scripts/maintenance_scenarios.py
python scripts/verify_acceptance.py
```

The current machine-readable results are in
[`reports/feature_experiment_metrics.json`](reports/feature_experiment_metrics.json).
Raw data and model artifacts are ignored by Git.

## Repository layout

```text
docs/             audit, methodology, presentation, interviews, business cases
notebooks/        EDA and modeling/error-analysis notebooks
scripts/          data download, EDA, experiments, SHAP, scenarios, acceptance
src/cmapss/       reusable loading, cleaning, feature, model, metric, business code
data/raw/         local FD001 files (gitignored)
reports/          generated metrics, tables, plots, and local model artifacts
```

## Limitations

FD001 is simulated, single-condition, and single-fault with only 100 independent
training engines. The 125-cycle cap limits high-RUL information; point
predictions have no calibrated uncertainty; feature importance is not causal;
and the business simulation lacks intervention effectiveness and real cost
data. Validate on additional C-MAPSS subsets and operational maintenance data
before applying to a real fleet.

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
python -c "import sklearn, xgboost, shap, pandas, numpy, matplotlib, seaborn, joblib; print('All dependencies OK')"
```

#### 2e. Download NASA data

```bash
python scripts/download_data.py
```

This downloads `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` into `data/raw/`.

#### 2f. Run the full pipeline

```bash
python scripts/eda.py
python scripts/run_experiment.py
python scripts/explain_model.py
python scripts/maintenance_scenarios.py
```

The grouped randomized searches take several minutes and may exceed 10 minutes on
some CPUs. Outputs go to `reports/` (metrics, CSVs, plots, and local artifacts).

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

Open `01_eda.ipynb` first. The existing `02_modeling_error_analysis.ipynb` reads
the legacy `reports/metrics.json`; run `python scripts/train_eval.py` first if
you want to reproduce that older rolling-only benchmark notebook.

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
python -c "import sklearn, xgboost, shap, pandas, numpy, matplotlib, seaborn, joblib; print('All dependencies OK')"
```

#### 3f. Download NASA data

```cmd
python scripts\download_data.py
```

#### 3g. Run the full pipeline

```cmd
python scripts\eda.py
python scripts\run_experiment.py
python scripts\explain_model.py
python scripts\maintenance_scenarios.py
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
| `python scripts/eda.py` | Generates FD001 integrity checks, summary tables, and EDA plots |
| `python scripts/run_experiment.py` | Compares raw/engineered features with grouped validation; selects then scores one final candidate |
| `python scripts/explain_model.py` | Generates SHAP global and per-engine explanations |
| `python scripts/maintenance_scenarios.py` | Simulates configurable priority and budget scenarios |
| `python scripts/train_eval.py` | Runs the earlier rolling-only benchmark and writes legacy `metrics.json` for notebook 02 |
| `python scripts/verify_acceptance.py` | Checks that all client requirements and outputs are present |

---

### 5. Expected outputs after the experiment scripts

| Location | What you get |
|----------|--------------|
| `reports/feature_experiment_metrics.json` | Six validation candidates, selection protocol, and selected official-test score |
| `reports/selected_per_engine_errors.csv` | Selected test prediction and error for each engine |
| `reports/eda_summary.json` and CSVs | EDA integrity and descriptive statistics |
| `reports/shap_*.json/csv` | Global and local model attributions |
| `reports/maintenance_*.json/csv` | Priority tiers and configurable budget scenarios |
| `reports/figures/*.png` | EDA, validation comparison, test errors, and SHAP plots |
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
- Run `python scripts/train_eval.py` first — notebook 02 reads legacy `reports/metrics.json`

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
│   ├── eda.py
│   ├── run_experiment.py
│   ├── explain_model.py
│   ├── maintenance_scenarios.py
│   ├── train_eval.py
│   └── verify_acceptance.py
├── src/cmapss/               # Pipeline source code
└── reports/                  # Generated metrics, CSVs, figures
```

---

C-MAPSS data is from NASA/PCoE. This repo is an independent ML pipeline built on the public dataset.

---

## High-level design (HLD)

The project is organized into **entry-point scripts**, a reusable `src/cmapss`
package, local input data, and generated reports. Scripts coordinate the
workflow; package modules contain the data and modeling operations.

```mermaid
flowchart TD
    A["NASA FD001 files<br/>data/raw/"] --> B["load.py<br/>read tables and schema"]
    B --> C["eda.py<br/>integrity, summaries, plots"]
    B --> D["run_experiment.py"]

    D --> E["split.py<br/>group engines into train / validation"]
    E --> F["cleaning.py<br/>fit drop-column diagnostics on train"]
    F --> G["features.py<br/>derive capped RUL and causal rolling features"]
    G --> H["models.py<br/>LR baseline; grouped RF / XGBoost tuning"]
    H --> I["evaluate.py + metrics.py<br/>validation comparison and selection"]
    I --> J["Refit selected candidate on all training engines"]
    J --> K["Predict each test engine's last observed cycle"]
    K --> L["reports/metrics, errors, plots, model artifacts"]

    L --> M["explain_model.py<br/>SHAP and feature explanations"]
    L --> N["maintenance_scenarios.py<br/>priority and budget simulations"]
    C --> O["reports/EDA summaries and figures"]
    L --> P["verify_acceptance.py<br/>integrity and behavior checks"]
```

### Main components

| Component | Responsibility |
|---|---|
| `scripts/` | Runnable workflow entry points: download data, EDA, run experiments, explain the selected model, simulate maintenance scenarios, and verify outputs. |
| `src/cmapss/config.py` | Shared paths, column names, random seed, RUL cap, rolling window, and tuning settings. |
| `src/cmapss/load.py`, `download.py` | Read the whitespace-delimited NASA files and obtain the expected FD001 files. |
| `src/cmapss/cleaning.py`, `features.py` | Identify training-derived columns to drop; create per-engine RUL labels and causal rolling inputs. |
| `src/cmapss/split.py`, `models.py`, `preprocess.py` | Keep engines grouped, build the model pipelines, tune tree models with grouped folds, and scale the linear model within its pipeline. |
| `src/cmapss/metrics.py`, `evaluate.py` | Calculate regression and asymmetric metrics, summarize errors, and generate evaluation plots. |
| `src/cmapss/interpret.py`, `business.py` | Provide tree importance and configurable maintenance-priority/budget logic. |
| `reports/` | Generated metrics, per-engine predictions/errors, plots, SHAP outputs, scenarios, and local model artifacts. |
| `notebooks/` | Exploratory and legacy modeling walkthroughs; the current reproducible experiment is run by the scripts. |

### Execution and data boundaries

1. `scripts/eda.py` loads the dataset and writes descriptive tables and plots.
2. `scripts/run_experiment.py` splits complete training engines before fitting
   cleaning diagnostics. It compares original versus engineered features and
   three models on the same engine-wise validation split.
3. Model selection uses validation metrics only. The selected candidate is
   refit on the run-to-failure training data, then evaluated on one final
   observed cycle per official test engine. Test RUL labels are for final
   scoring, not model selection.
4. `scripts/explain_model.py` and `scripts/maintenance_scenarios.py` use the
   selected-model outputs to create explanations and assumption-based business
   scenarios. They do not change the model selection.
5. `scripts/verify_acceptance.py` checks expected files, dataset properties,
   grouped evaluation behavior, causal rolling edge cases, and generated
   outputs.

`scripts/train_eval.py` is retained as a **legacy rolling-only benchmark**; it
writes `reports/metrics.json` for the older modeling notebook. It is separate
from the raw-versus-engineered experiment in `scripts/run_experiment.py`.
