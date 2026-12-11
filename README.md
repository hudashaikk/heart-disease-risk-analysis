# Heart Disease Prediction and Risk Analysis

An end-to-end data science project that predicts the probability of heart disease from clinical measurements. It covers data cleaning with **Pandas**, model training with **Scikit-learn**, a **Flask** web app for live predictions, and a **Power BI** dashboard for exploring diagnostic indicators.

**Tech stack:** Python, Pandas, NumPy, Scikit-learn, Flask, Power BI

> **Disclaimer:** This is an educational project. It is not a medical device and must not be used for diagnosis or treatment decisions.

---

## Screenshots

### Web app
![Web app](images/web_app.png)

### Power BI dashboard
![Dashboard overview](images/dashboard_overview.png)
![Diagnostic indicators](images/dashboard_indicators.png)
![Model performance](images/dashboard_model.png)

---

## What this project does

1. **Cleans the data** with Pandas: converts types, handles missing values (including zero cholesterol values, which are not physiologically possible), removes duplicates, and checks feature correlations with the target.
2. **Trains and compares two models** (Logistic Regression and Random Forest) using Scikit-learn pipelines. Imputation and scaling happen inside each pipeline, so no information leaks from the test set into training.
3. **Evaluates** with 5-fold cross-validation on the training set and a stratified 80/20 hold-out test set, reporting accuracy, precision, recall, F1 and ROC-AUC.
4. **Serves the best model** in a Flask web app. A user enters 13 clinical measurements and receives a risk probability with a Low / Moderate / High band.
5. **Exports predictions** to CSV files that feed a three-page Power BI dashboard.

## Results

Evaluated on a held-out test set (20% of the data, stratified).

<!-- Replace this table with the output of the command in "Generate the results table" below -->

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | _fill in_ | _fill in_ | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| Random Forest | _fill in_ | _fill in_ | _fill in_ | _fill in_ | _fill in_ | _fill in_ |

Recall is the metric that matters most for screening, because missing a patient with the disease costs more than a false alarm. The model used in the web app was chosen on test-set ROC-AUC.

With roughly 300 patients, the test set holds only about 60 people, so these figures are indicative rather than precise.

## Dashboard pages

| Page | What it shows |
|---|---|
| **Overview** | Total patients, disease rate, average predicted risk, risk-level breakdown, disease rate by age group, with slicers for sex, age group and chest pain type |
| **Diagnostic indicators** | Age vs maximum heart rate by risk level, disease rate by cholesterol band, exercise-induced chest pain, chest pain type matrix, and the 15 highest-risk patients |
| **Model performance** | Metric comparison between the two models and the top features driving the model |

The Power BI file is in [`powerbi/heart_dashboard.pbix`](powerbi/heart_dashboard.pbix).

## Project structure

```
heart-disease-risk-analysis/
├── app.py                    # Flask app and /api/predict endpoint
├── train_model.py            # cleaning, training, evaluation, Power BI exports
├── templates/
│   └── index.html            # web app page
├── data/
│   ├── raw/heart.csv         # input dataset
│   └── processed/            # CSVs generated for Power BI
├── powerbi/
│   └── heart_dashboard.pbix
├── images/                   # screenshots used in this README
├── requirements.txt
└── README.md
```

## How to run it

**1. Clone and install**

```bash
git clone https://github.com/hudashaikk/heart-disease-risk-analysis.git
cd heart-disease-risk-analysis
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac / Linux
pip install -r requirements.txt
```

**2. Train the model**

```bash
python train_model.py
```

This prints the model comparison, saves `model.joblib`, and writes three CSVs to `data/processed/`.

**3. Start the web app**

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser.

### Generate the results table

After training, this prints your metrics as a Markdown table you can paste into the Results section above:

```bash
python -c "import pandas as pd; m=pd.read_csv('data/processed/model_metrics.csv'); print('| '+' | '.join(m.columns)+' |'); print('|'+'---|'*len(m.columns)); [print('| '+' | '.join(str(v) for v in r)+' |') for r in m.values]"
```

## API

The web app is backed by a small JSON endpoint.

`POST /api/predict`

```json
{
  "age": 64, "sex": 1, "cp": 3, "trestbps": 150, "chol": 280, "fbs": 1,
  "restecg": 1, "thalach": 105, "exang": 1, "oldpeak": 3.0,
  "slope": 1, "ca": 2, "thal": 3
}
```

Response:

```json
{ "probability": 0.88, "level": "High" }
```

## Dataset

Heart disease dataset based on the UCI Cleveland data (about 300 patients, 13 clinical features). 

Feature coding follows the Kaggle version of the file (for example `cp` is 0 to 3). In that version `target = 1` means no disease, so `train_model.py` flips it so that **1 means heart disease**. If you use a different version of the dataset, check its data dictionary against the `FIELDS` list in `app.py` and the target line in `train_model.py`.

## Limitations

- Small dataset (about 300 patients) from a single source, with no external validation.
- Risk scores in the dashboard come from a model trained on the same data, so they illustrate the model rather than prove its accuracy.
- Probability bands (Low below 33%, Moderate 33 to 66%, High above 66%) are simple thresholds, not clinically validated cut-offs.
- Not a clinical tool.

## Possible next steps

- Hyperparameter tuning and a calibration check on the predicted probabilities
- Explainability for individual predictions (for example SHAP values)
- Validation on a second heart disease dataset
- Deploying the app online (Render or PythonAnywhere)

## Author

**NOOR UL HUDA**
[GitHub](https://github.com/hudashaikk) · [LinkedIn](https://www.linkedin.com/in/huda-shaikk2525)
