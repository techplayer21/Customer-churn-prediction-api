# Customer Churn Prediction API

## Overview

An end-to-end machine learning project for predicting customer churn using classical machine learning algorithms.

The project includes:

* Data preprocessing
* Model training
* Model evaluation
* Model persistence
* FastAPI inference service
* Docker containerization

---

## Tech Stack

* Python
* Pandas
* NumPy
* Scikit-Learn
* FastAPI
* Joblib
* Docker
* Git/GitHub

---

## Project Structure

customer-churn-prediction/

├── app.py

├── train.py

├── requirements.txt

├── Dockerfile

├── README.md

├── models/

└── data/

---

## Features

### Data Processing

* Missing value handling
* Label Encoding
* Train/Test Split

### Machine Learning Models

* Logistic Regression
* Decision Tree
* Random Forest

### Evaluation Metrics

* Accuracy Score
* Confusion Matrix
* Classification Report

### Deployment

* FastAPI REST API
* Dockerized Service

---

## Run Locally

Install dependencies:

pip install -r requirements.txt

Train model:

python train.py

Run API:

uvicorn app:app --reload

---

## Docker

Build image:

docker build -t churn-api .

Run container:

docker run -p 8000:8000 churn-api

---

## Author

Yash Raj
