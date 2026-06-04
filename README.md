#  Predictive Maintenance — ML Pipeline

An end-to-end machine learning pipeline for predicting industrial equipment failures using synthetic sensor data. The pipeline covers data generation, feature engineering, model training, evaluation, and HTML report generation.

---

##  Project Structure

```
predictive_maintenance/
│
├── main.py                        # Pipeline entry point (run this)
│
├── data/
│   ├── __init__.py
│   └── generate_data.py           # Synthetic sensor data generator
│
├── models/
│   ├── __init__.py
│   ├── trainer.py                 # Model training, evaluation & selection
│   └── best_model.pkl             # Saved best model (generated at runtime)
│
├── utils/
│   ├── __init__.py
│   └── feature_engineering.py    # Rolling stats, lag, domain features
│
├── reports/
│   ├── __init__.py
│   ├── report_generator.py       # HTML report builder
│   └── ml_report.html            # Generated report (created at runtime)
│
├── notebooks/
│   └── exploration.ipynb         # Jupyter notebook for EDA
│
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py          # Unit tests (pytest)
│
├── configs/
│   └── config.yaml               # Pipeline hyperparameters & paths
│
├── requirements.txt              # Python dependencies
├── .gitignore
└── README.md
```

---

##  Setup

### 1. Clone & Navigate
```bash
git clone <your-repo-url>
cd predictive_maintenance
```

### 2. Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate       # macOS/Linux
venv\Scripts\activate          # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

##  Running the Pipeline

```bash
python main.py
```

This executes all 5 pipeline steps in sequence:

| Step | Description |
|------|-------------|
| 1 | Generate 5,000 synthetic sensor readings across 4 machines |
| 2 | Engineer 100+ features (rolling stats, lag, domain-derived) |
| 3 | Train & cross-validate 4 ML classifiers |
| 4 | Compute feature importances |
| 5 | Save the best model and generate an HTML report |

---

##  Models Trained

| Model | Notes |
|-------|-------|
| Random Forest | Ensemble of 200 trees, balanced class weights |
| Gradient Boosting | 150 estimators, learning rate 0.08 |
| Extra Trees | 200 estimators, fast training |
| Logistic Regression | Baseline linear model |

The best model is selected by **test ROC-AUC** and saved to `models/best_model.pkl`.

---

##  Sensors Simulated

| Sensor | Unit | Normal Range |
|--------|------|-------------|
| Temperature | °C | ~65 ± 5 |
| Vibration | mm/s | ~2.5 ± 0.5 |
| Pressure | bar | ~5.0 ± 0.3 |
| Current | A | ~15 ± 2 |
| RPM | RPM | ~1500 ± 50 |
| Oil Level | % | ~75 ± 5 |
| Humidity | % | ~45 ± 10 |

Three failure patterns are injected: **overheating**, **bearing wear**, and **hydraulic pressure drop** (~20% failure rate total).

---

##  Feature Engineering

Features are derived in 5 categories:

- **Rolling Statistics** — mean, std, max over windows of 5, 10, 20 samples
- **Lag Features** — sensor readings at lag 1, 3, 6 timesteps
- **Rate of Change** — first-order deltas per sensor
- **Domain-Derived** — thermal stress index, mechanical wear index, lubrication health, vibration spike ratio, power proxy
- **Temporal** — hour of day, day of week, shift, weekend flag

---

##  Output

After running the pipeline:

- `models/best_model.pkl` — serialized best model with metrics
- `reports/ml_report.html` — interactive HTML report with:
  - ROC curves per model
  - Confusion matrices
  - Feature importance bar chart
  - Model comparison table

---

##  Running Tests

```bash
pytest tests/ -v
```

Tests cover data generation shape/validity and feature engineering correctness.

---

##  Jupyter Notebook

For exploratory analysis:

```bash
jupyter notebook notebooks/exploration.ipynb
```

---

##  Key Dependencies

| Package | Purpose |
|---------|---------|
| `scikit-learn` | Model training & evaluation |
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `pyyaml` | Config file parsing |
| `pytest` | Unit testing |
| `jupyter` | Notebook exploration |

---

##  Extending the Pipeline

- **Add a new model**: Register it in the `MODELS` dict in `models/trainer.py`
- **Add a new sensor**: Extend `generate_sensor_data()` in `data/generate_data.py` and add it to `sensor_cols` in `utils/feature_engineering.py`
- **Tune config**: Edit `configs/config.yaml` and wire parameters into `main.py`
- **Real data**: Replace `generate_sensor_data()` with a CSV loader or database query

---

##  License

MIT License — free to use and modify.
