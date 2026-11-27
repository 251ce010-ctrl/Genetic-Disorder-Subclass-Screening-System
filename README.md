# 🧬 Genetic Disorder Subclass Screening System

### AI-Based Genetic Disorder Screening Using Support Vector Machine (SVM)

## 1. Project Overview

The Genetic Disorder Subclass Screening System is an educational machine learning prototype that uses a Support Vector Machine (SVM) algorithm to predict genetic disorder subclasses based on patient information, genetic history, and symptoms.

The project demonstrates data preprocessing, exploratory data analysis, machine learning model development, model evaluation, Flask API integration, and Streamlit application development.

**Disclaimer:** This project is for educational purposes only. It is not a medical diagnosis tool and must not replace professional medical advice.

## 2. Live Project Links

- **Streamlit Web Application:** https://genetic-disorder-subclass-screening-system-gfcc7j5pqwbeizv6nmj.streamlit.app/
- **Flask API:** https://genetic-disorder-flask-api.onrender.com
- **GitHub Repository:** https://github.com/251ce010-ctrl/Genetic-Disorder-Subclass-Screening-System
- **Google Colab Notebook:** https://colab.research.google.com/github/251ce010-ctrl/Genetic-Disorder-Subclass-Screening-System/blob/main/Genetic_Disorder_Subclass_Screening_System.ipynb

## 3. Problem Statement

Genetic disorder datasets contain patient information, family history, genetic details, and symptom-related features. Identifying disorder subclasses from these details can be challenging.

This project explores the use of machine learning to classify genetic disorder subclasses and provide an educational screening result based on the supplied information.

## 4. Dataset

**Dataset Name:** Predict the Genetic Disorders Dataset

**Source:** Kaggle

**Dataset Link:**  
https://www.kaggle.com/datasets/aibuzz/predict-the-genetic-disorders-datasetof-genomes/data

**Target Variable:** Disorder Subclass
## 5. Data Preprocessing and EDA

The dataset is cleaned and prepared before training the machine learning model.

The preprocessing steps include:

- Handling missing and invalid values.
- Removing unnecessary patient identification and personal information columns.
- Encoding categorical features.
- Handling numerical and categorical data.
- Preparing input features and target variable.
- Splitting the dataset into training and testing sets.

Exploratory Data Analysis (EDA) is performed to understand the dataset, feature distributions, and disorder subclass distribution.

## 6. Machine Learning Model Development

The project uses the **Support Vector Machine (SVM)** algorithm for genetic disorder subclass classification.

Three SVM kernels are compared:

- Linear Kernel
- Polynomial Kernel
- Radial Basis Function (RBF) Kernel

Cross-validation is used to compare model performance and select the suitable kernel.

The trained model is saved as `svm_model.pkl` for application integration.

## 7. Model Evaluation

The model is evaluated using the following metrics:

- Accuracy
- Macro F1-score
- Classification Report
- Confusion Matrix
- Cross-validation
- Majority Class Baseline

### Evaluation Results

| Metric | Result |
|---|---:|
| Best Kernel | RBF |
| Accuracy | 34.78% |
| Macro F1-score | 0.304 |
| Majority Class Baseline | 25.83% |

The results show that the SVM model performs above the majority-class baseline on the evaluated test data.

Some disorder subclasses may have lower recall due to class imbalance and differences in the number of training samples.

## 8. Application Development

### Streamlit Frontend

The Streamlit application provides a user-friendly interface to:

- Enter patient information.
- Submit genetic and symptom-related details.
- Display the predicted disorder subclass.
- Display relative class scores.
- View model performance metrics.
- View classification report and confusion matrix.

### Flask Backend

Flask is used to provide the prediction API.

**API Endpoint:**

`POST /predict`

The API receives patient information in JSON format and returns the predicted disorder subclass.

The Flask API is integrated with the Streamlit frontend.

## 9. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Support Vector Machine (SVM)
- Flask
- Flask-CORS
- Streamlit
- Matplotlib
- Seaborn
- Joblib
- Git and GitHub

## 10. Project Structure

```text
Genetic-Disorder-Subclass-Screening-System/
│
├── app.py
├── flask_api.py
├── train_model.py
├── svm_model.pkl
├── model_results.json
├── train_genetic_disorders.csv
├── requirements.txt
├── requirements-render.txt
├── Genetic_Disorder_Subclass_Screening_System.ipynb
└── README.md
```

## 11. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/251ce010-ctrl/Genetic-Disorder-Subclass-Screening-System.git
```

### Step 2: Open the Project Folder

```bash
cd Genetic-Disorder-Subclass-Screening-System
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run Flask API

Open the first terminal:

```bash
python flask_api.py
```

### Step 5: Run Streamlit Application

Open another terminal:

```bash
python -m streamlit run app.py
```

The Streamlit application will open in the browser.

## 12. Deployment

The project is deployed using:

- **Streamlit Community Cloud:** For the frontend application.
- **Render:** For the Flask prediction API.
- **GitHub:** For source code hosting and version control.

## 13. Limitations

- Prediction performance depends on the quality and distribution of the dataset.
- Class imbalance may affect the prediction of certain disorder subclasses.
- The model cannot replace genetic testing or professional medical evaluation.
- The system is developed only as an educational machine learning prototype.

## 14. Future Enhancements

- Improve model performance using advanced machine learning techniques.
- Handle class imbalance more effectively.
- Improve prediction performance for low-recall subclasses.
- Explore additional genetic and clinical features.
- Enhance the user interface and reporting features.

## 15. Conclusion

The Genetic Disorder Subclass Screening System demonstrates how machine learning can be applied to genetic disorder subclass classification. The project integrates data preprocessing, SVM model development, model evaluation, Flask API integration, and Streamlit deployment into a single educational prototype.

**Disclaimer:** This system is intended only for educational purposes and must not be used for medical diagnosis or treatment decisions.

## 5
