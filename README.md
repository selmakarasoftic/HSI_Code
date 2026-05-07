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