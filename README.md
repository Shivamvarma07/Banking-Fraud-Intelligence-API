# Banking Fraud Intelligence API

A Machine Learning-powered REST API for detecting
potential fraudulent banking transactions.

## Project Overview

This project uses a trained Random Forest classifier
to estimate fraud probability and classify transactions
using a configurable decision threshold.

## Technology Stack

- Python
- Flask
- Scikit-learn
- Pandas
- NumPy
- Joblib
- Gunicorn

## Project Structure

Banking_Fraud_Intelligence_API/
|
|-- app.py
|-- requirements.txt
|-- Procfile
|-- README.md
|
|-- models/
    |-- rf_reduced_bundle.joblib

## API Endpoints

### GET /

Returns API service information.

### GET /health

Checks API availability.

### POST /predict

Accepts a JSON transaction containing 15
pre-engineered features and returns a fraud prediction.

## Prediction Response

The API returns:

- Fraud probability
- Binary prediction
- Risk level
- Classification threshold

## Model Information

Model: Random Forest Classifier

Decision threshold: 0.6

## Installation

Install dependencies:

pip install -r requirements.txt

## Run Locally

gunicorn app:app --bind 0.0.0.0:5000

## Important Input Requirement

The current API expects all 15 engineered features.

It does not yet perform feature engineering from raw
banking transaction records or maintain transaction
history for behavioural features.

## Limitations and Production Considerations

This is a portfolio and demonstration project.

A production banking deployment would additionally
require authentication, authorization, encrypted
communication, secure data handling, monitoring,
logging, and a reliable feature engineering pipeline.

Do not submit real customer banking information to
this demonstration API.

## Author

Banking Fraud Analytics Portfolio Project
