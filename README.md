# Resume Classification AI

## Model included
The supplied resume_classifier.joblib is included. scikit-learn is pinned to 1.6.1, the version recorded in the model. Python 3.12 is recommended.

## Deploy
Upload app.py, preprocessing.py, requirements.txt, README.md and resume_classifier.joblib to the root of a GitHub repository. Do not upload the original dataset or notebook outputs containing personal information. The model vocabulary may also retain personal information: review before public sharing. Visit https://share.streamlit.io, create an app, select the repository and branch, and set main file path to app.py. Choose a compatible Python version in advanced settings and deploy.

## Local test
`pip install -r requirements.txt`

`streamlit run app.py`

The app reproduces the notebook's inference preprocessing and uses the exported TF-IDF + LinearSVC pipeline. It does not retrain or store uploaded resumes. PDF extraction supports text-based PDFs, not scanned images. This is a small-dataset demonstration, not a hiring decision system.
