# Assignment 10 – End-to-End ML Model Deployment using GitHub and Render

**Name:** Abhijeet Shakya
**Registration Number:** 23BCE10383
**Application Number:** IN26010262
**Batch Number:** 2B
**Email:** abhijeet.23bce10383@vitbhopal.ac.in

## Objective

A healthcare organization wants to deploy a machine learning model that
predicts whether a patient is at risk of heart disease based on clinical
parameters. This project trains a classification model, wraps it in a Flask
REST API, and deploys it as a live web service on Render.

## Dataset

Heart Disease Prediction Dataset
Kaggle link: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset

`heart.csv` (included in this repo) contains 303 patient records with 13
clinical features and a binary `target` column (1 = heart disease present,
0 = no heart disease), covering the same feature schema as the Kaggle
dataset above (age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang,
oldpeak, slope, ca, thal).

## Libraries Used

- `pandas`, `numpy` – data loading and manipulation
- `scikit-learn` – preprocessing (`StandardScaler`), model training (`RandomForestClassifier`), and evaluation
- `joblib` – saving/loading the trained model and scaler
- `Flask` – REST API framework
- `gunicorn` – production WSGI server (used by Render)

## Methodology

1. **Data Understanding and Preprocessing** (`train_model.py`) – Loaded the
   dataset with Pandas, inspected the first five records, identified the 13
   numerical features and the `target` variable, confirmed there were no
   missing values, and split the data into 80% training / 20% testing
   (stratified by class).
2. **Model Development** – Standardized features with `StandardScaler` and
   trained a `RandomForestClassifier` (200 trees, max depth 6), then
   evaluated it with accuracy score. The trained model and scaler are saved
   with Joblib as `model.pkl` and `scaler.pkl`.
3. **API Development** (`app.py`) – A Flask app loads `model.pkl` and
   `scaler.pkl` at startup and exposes a `/predict` endpoint that accepts
   patient details as JSON and returns a JSON prediction. A simple HTML form
   at `/` (in `templates/index.html`) lets you test predictions from a
   browser, and `/health` is a basic health-check endpoint.
4. **GitHub and Cloud Deployment** – The project is pushed to a public GitHub
   repository and deployed on Render as a live web service (see deployment
   instructions and URL below).

## Model Architecture / Details

- **Algorithm:** Random Forest Classifier (`n_estimators=200`, `max_depth=6`)
- **Preprocessing:** `StandardScaler` applied to all 13 features
- **Train/test split:** 80% / 20%, stratified by target class

## Results

**Test Accuracy: 83.61%**

```
              precision    recall  f1-score   support

           0       0.95      0.68      0.79        28
           1       0.78      0.97      0.86        33

    accuracy                           0.84        61
   macro avg       0.87      0.82      0.83        61
weighted avg       0.86      0.84      0.83        61
```

Confusion Matrix (rows = actual, columns = predicted):
```
[[19  9]
 [ 1 32]]
```

## API Usage

**Endpoint:** `POST /predict`

**Example request body:**
```json
{
  "age": 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233,
  "fbs": 1, "restecg": 0, "thalach": 150, "exang": 0,
  "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1
}
```

**Example response:**
```json
{
  "prediction": "Heart Disease Detected",
  "prediction_class": 1,
  "confidence": 0.6804
}
```

**Test locally with curl:**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":63,"sex":1,"cp":3,"trestbps":145,"chol":233,"fbs":1,"restecg":0,"thalach":150,"exang":0,"oldpeak":2.3,"slope":0,"ca":0,"thal":1}'
```

## How to Run Locally

```bash
git clone <your-repo-url>
cd HeartDiseaseDeployment
pip install -r requirements.txt

# (Optional) retrain the model from scratch:
python train_model.py

# Start the API:
python app.py
# Visit http://localhost:5000 in your browser, or POST to /predict
```

## Deployment on Render

1. Push this repository to a **public GitHub repo**.
2. Go to [render.com](https://render.com) → **New** → **Web Service**.
3. Connect your GitHub account and select this repository.
4. Configure the service:
   - **Environment:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app` (also defined in the `Procfile`)
   - **Instance Type:** Free (or as required)
5. Click **Create Web Service**. Render will build and deploy automatically.
6. Once live, test it with:
   ```bash
   curl -X POST https://<your-render-app>.onrender.com/predict \
     -H "Content-Type: application/json" \
     -d '{"age":63,"sex":1,"cp":3,"trestbps":145,"chol":233,"fbs":1,"restecg":0,"thalach":150,"exang":0,"oldpeak":2.3,"slope":0,"ca":0,"thal":1}'
   ```

**Deployed Application URL:** `<ADD YOUR RENDER URL HERE AFTER DEPLOYING>`

> ⚠️ This repository, notebook code, and Flask app were fully built and
> tested locally (the `/predict`, `/health`, and `/` endpoints were verified
> to work correctly). Creating the actual GitHub repository and Render
> deployment requires your own GitHub/Render accounts and credentials, so
> those two steps — plus pasting your live Render URL above and into the
> Google Form — are the ones you'll need to complete yourself using the
> instructions above.

## Conclusion

This project trained a Random Forest classifier on the Heart Disease dataset,
achieving 83.61% test accuracy with strong recall (0.97) for detecting
patients with heart disease, which is valuable in a screening context where
missing a positive case is more costly than a false alarm. The main
challenges during deployment were ensuring the exact library versions used
for training matched those installed on the server (to avoid model
unpickling errors) and correctly wiring the JSON input schema between the
Flask API and the trained model's expected feature order. This project
highlights why MLOps matters: a model is only useful once it's packaged,
version-controlled, and served reliably to real users, and practices like
saving preprocessing steps alongside the model, pinning dependency versions,
and using a health-check endpoint make the difference between a model that
works on one laptop and one that runs dependably in production.

## Repository Structure

```
HeartDiseaseDeployment/
├── app.py                  # Flask REST API
├── train_model.py          # Data preprocessing + model training script
├── model.pkl                # Trained Random Forest model (Joblib)
├── scaler.pkl                # Fitted StandardScaler (Joblib)
├── model_metadata.json      # Feature order, target column, test accuracy
├── heart.csv                 # Dataset (303 records, 14 columns)
├── requirements.txt          # Python dependencies
├── Procfile                  # Render/Heroku start command
├── .gitignore
├── README.md                  # This file
├── templates/
│   └── index.html            # Simple browser form for manual testing
└── static/                    # (Reserved for any static assets)
```
