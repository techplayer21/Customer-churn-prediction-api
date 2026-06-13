# Customer Churn Prediction API

An end-to-end Machine Learning project that predicts customer churn using classical ML algorithms and serves predictions through a FastAPI REST API.

## Live Demo

API:
https://customer-churn-prediction-api.onrender.com

Docs:
https://customer-churn-prediction-api-pty6.onrender.com/docs

## Tech Stack

* Python
* Pandas
* NumPy
* Scikit-Learn
* FastAPI
* Joblib
* Docker
* Git/GitHub

## Features

* Data preprocessing
* Label encoding
* Train/Test split
* Logistic Regression
* Decision Tree
* Random Forest
* Model evaluation
* FastAPI deployment
* Docker containerization

## Project Structure

```text
customer-churn-prediction/

├── app.py
├── train.py
├── requirements.txt
├── Dockerfile
├── models/
└── data/
```

## Run Locally

```bash
pip install -r requirements.txt

python train.py

uvicorn app:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

## Author

Yash Raj
