# Sentiment Aware Movie Review Classification for Human Decision Support

This repository contains the implementation, experiment outputs, visualizations, and Streamlit prototype for the research paper:

**Sentiment Aware Movie Review Classification for Human Decision Support: A Classical NLP Pipeline on the IMDB 50K Dataset**

The project focuses on sentiment classification of IMDB movie reviews using a classical Natural Language Processing and machine learning pipeline. The goal of the project is not only to classify reviews as positive or negative, but also to show how sentiment predictions can be used in a human-facing decision-support interface.

---

## Project Description

The project uses the **IMDB Dataset of 50K Movie Reviews**, which contains 50,000 labeled movie reviews divided into positive and negative sentiment classes.

The implemented pipeline includes:

- text cleaning and preprocessing,
- tokenization,
- stopword removal,
- lemmatization,
- TF-IDF feature extraction,
- model training and evaluation,
- stratified 5-fold cross-validation,
- hyperparameter tuning,
- ablation analysis,
- statistical significance testing,
- error analysis,
- Streamlit prototype for human-system interaction.

The following classical machine learning models were evaluated:

- Multinomial Naive Bayes,
- Logistic Regression,
- Linear SVM,
- Random Forest with TruncatedSVD.

The final selected model is the tuned Logistic Regression model because it achieved the best overall performance in the experiments.

---

## Human-System Interaction Component

Besides the machine learning experiments, the project includes a Streamlit prototype interface.

The prototype demonstrates how sentiment classification can be presented to users as decision support. It allows the user to enter a movie review and then displays:

- predicted sentiment,
- confidence score,
- short human-system interaction note,
- user feedback option.

The interface is designed to support transparency, human control, trust calibration, and feedback-based improvement. The prediction is not presented as a final judgment, but as support for human interpretation.

---

## Repository Structure

```text
HSI_Code/
│
├── README.md
├── requirements.txt
├── app.py
├── HSI_IMDB_Final_Code.ipynb
│
├── data/
│   └── README.md
│
├── outputs/
│   ├── final_sentiment_model.joblib
│   ├── model_test_results.csv
│   ├── model_cross_validation_results.csv
│   ├── tuned_model_results.csv
│   ├── best_hyperparameters.csv
│   ├── ablation_results.csv
│   ├── significance_tests.csv
│   ├── error_analysis_summary.csv
│   ├── misclassified_reviews_for_manual_analysis.csv
│   └── dataset_summary.csv
│
└── figures/
    ├── fig1_sentiment_distribution.png
    ├── fig2_token_count_distribution.png
    ├── fig3_accuracy_comparison.png
    ├── fig4_roc_all_models.png
    ├── fig_ablation_study_f1.png
    ├── fig_error_analysis.png
    ├── confusion_matrix_logistic_regression.png
    ├── confusion_matrix_linear_svm.png
    ├── confusion_matrix_multinomial_naive_bayes.png
    └── confusion_matrix_random_forest_svd.png
```

---

## Folder and File Overview

### `HSI_IMDB_Final_Code.ipynb`

This notebook contains the main experimental workflow. It includes dataset loading, preprocessing, feature extraction, model training, evaluation, cross-validation, hyperparameter tuning, ablation study, statistical testing, error analysis, and saving of results.

### `app.py`

This file contains the Streamlit prototype interface. The app loads the saved final model from the `outputs/` folder and allows users to enter a movie review, view the predicted sentiment, see the confidence score, and provide feedback.

### `requirements.txt`

This file contains the Python libraries required to run the notebook and the Streamlit prototype.

### `data/`

This folder is intended for the dataset. The dataset itself is not included directly in the repository because it is publicly available through Kaggle. The `data/README.md` file explains where to download the dataset and how to place it in the project.

### `outputs/`

This folder contains generated output files from the experiments, including model results, cross-validation results, tuned model results, ablation results, statistical significance results, error analysis files, and the saved final model.

### `figures/`

This folder contains generated visualizations used for analysis and in the paper, such as dataset distribution, token count distribution, model comparison charts, ROC curves, ablation study visualization, error analysis chart, and confusion matrices.

---

## Environment Setup

The project was developed in a Python notebook-based environment using a standard CPU runtime. No GPU is required because the project uses classical machine learning models.

To install the required libraries, run:

```bash
pip install -r requirements.txt
```

The main libraries used in this project are:

- pandas
- NumPy
- scikit-learn
- NLTK
- SciPy
- statsmodels
- matplotlib
- joblib
- Streamlit

---

## Running the Experiments

To reproduce the experiments, open and run the notebook:

```text
HSI_IMDB_Final_Code.ipynb
```

The notebook performs the full machine learning workflow and generates result files and figures.

The main steps in the notebook are:

1. loading the dataset,
2. preprocessing the reviews,
3. extracting TF-IDF features,
4. training and evaluating models,
5. performing stratified 5-fold cross-validation,
6. tuning model hyperparameters,
7. running ablation experiments,
8. performing statistical significance testing,
9. analyzing misclassified reviews,
10. saving outputs and figures.

---

## Running the Streamlit Prototype

To run the Streamlit interface, use:

```bash
streamlit run app.py
```

The application loads the trained model from:

```text
outputs/final_sentiment_model.joblib
```

The prototype allows the user to enter a movie review and receive a sentiment prediction with a confidence score. It also includes a feedback option to demonstrate the human-in-the-loop concept.

---

## Authors

Dželila Mehanović
Ilma Gusinac
Selma Karasoftić  
Omar Osmanović  
