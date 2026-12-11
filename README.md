
# Resume Classification using Machine Learning and NLP

## Project Overview

This project automates resume classification using Natural Language Processing (NLP) and Machine Learning. It converts unstructured resume text into numerical features using TF-IDF and predicts the appropriate job category using a trained Linear Support Vector Machine (SVM).

The model is deployed through a Streamlit web application that enables users to upload resumes and receive instant classification results.

## Project Objectives

- Automate resume classification using Machine Learning.
- Identify category-specific technical skills and keywords.
- Perform Exploratory Data Analysis on resume documents.
- Compare multiple classification algorithms.
- Optimize model performance using hyperparameter tuning.
- Deploy the trained model as an interactive web application.

## Dataset

The source dataset contains 80 resume documents in PDF, DOCX and DOC formats.

The deployed model supports the following categories:

- PeopleSoft
- React Developer
- SQL Developer
- Workday

The original dataset is excluded from the public repository to protect personal and confidential information.

## Project Methodology

### 1. Exploratory Data Analysis (EDA)

- Analyzed resume category distribution.
- Identified missing values and duplicate candidates.
- Analyzed resume length and technical skill frequency.
- Performed unigram and bigram analysis.
- Generated category-wise word clouds.
- Visualized technical skill distributions using heatmaps.

### 2. NLP and Data Preprocessing

- Extracted text from resume documents.
- Performed text cleaning and normalization.
- Applied lemmatization using spaCy.
- Converted textual data into numerical features using TF-IDF.
- Applied word-level n-gram feature extraction.

### 3. Model Building

Trained and compared the following Machine Learning algorithms:

- Logistic Regression
- Multinomial Naive Bayes
- Linear Support Vector Machine (LinearSVC)
- Random Forest
- K-Nearest Neighbors (KNN)

Used a stratified 80/20 train-test split for model evaluation.

### 4. Hyperparameter Tuning

- Applied GridSearchCV for hyperparameter optimization.
- Used Repeated Stratified K-Fold Cross-Validation.
- Optimized TF-IDF and classification model parameters.
- Used Macro F1-Score for model selection.

### 5. Model Evaluation

Evaluated model performance using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

Linear SVM was selected as the final deployment model.

### 6. Model Deployment

The final trained TF-IDF and Linear SVM pipeline was saved using Joblib and integrated into a Streamlit web application for real-time resume classification.

## Application Features

- Resume upload in PDF, DOCX and TXT formats.
- Manual resume text input.
- Automatic text preprocessing.
- Real-time resume classification.
- Predicted job category.
- Model decision score visualization.
- Interactive and user-friendly interface.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, WordCloud |
| Natural Language Processing | spaCy, TF-IDF |
| Machine Learning | Scikit-learn |
| Hyperparameter Tuning | GridSearchCV |
| Model Serialization | Joblib |
| Document Extraction | pypdf, python-docx |
| Web Application | Streamlit |
| Version Control | Git, GitHub |

## Project Architecture

Resume Upload
        ↓
Text Extraction
        ↓
NLP Preprocessing
        ↓
TF-IDF Feature Extraction
        ↓
Trained Linear SVM Model
        ↓
Resume Category Prediction

## Repository Structure

    Resume-Classification/
    ├── app.py
    ├── preprocessing.py
    ├── resume_classifier.joblib
    ├── requirements.txt
    └── README.md

## Installation and Execution

Install the required dependencies:

    pip install -r requirements.txt

Run the Streamlit application:

    streamlit run app.py

## Deployment

The application is designed for deployment on Streamlit Community Cloud using GitHub integration.

## Future Enhancements

- Expand the dataset with additional job categories.
- Improve model accuracy using larger datasets.
- Implement BERT-based resume classification.
- Add resume skill extraction.
- Implement resume and job description matching.
- Support batch resume classification.
- Add OCR support for scanned resumes.

## Limitations

- Model predictions are limited to the trained job categories.
- The small dataset may limit generalization.
- Model decision scores are not calibrated probabilities.
- This application is intended for educational purposes and should not be used as a standalone hiring decision system.

## Conclusion

This project demonstrates an end-to-end Machine Learning and NLP workflow, including data analysis, text preprocessing, feature extraction, model building, hyperparameter tuning, evaluation and web application deployment.

## Author

Vinay Kumar Nelavalli
