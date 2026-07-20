# Artificial Neural Networks: Predicting Student Outcomes

## Project Overview

This project explores the application of Artificial Neural Networks (ANNs) to predict student academic outcomes: 'Dropout', 'Enrolled', or 'Graduate'. Leveraging a comprehensive dataset encompassing student demographics, academic performance, and socioeconomic factors, we build and evaluate a Feedforward Neural Network using TensorFlow/Keras. The goal is to identify key factors influencing student success and inform targeted interventions in educational institutions.

## Dataset

The dataset `ann-datatset.csv` contains **4424 entries** and **37 columns**, with each row representing a student. The features include:

*   **Demographic Information:** Marital status, age at enrollment, nationality, gender.
*   **Academic Performance:** Previous qualification, admission grade, curricular units (credited, enrolled, evaluations, approved, grades) for both 1st and 2nd semesters.
*   **Socioeconomic Factors:** Mother's/Father's qualification and occupation, unemployment rate, inflation rate, GDP.
*   **Financial Status:** Debtor status, tuition fees up to date, scholarship holder status.

The **target variable** (`Target`) is categorical, indicating one of three possible outcomes: 'Dropout', 'Enrolled', or 'Graduate'.

## Prediction Task

The primary objective is to develop a multi-class classification model that predicts a student's `Target` status. This model can help educational institutions understand the factors contributing to various academic outcomes and implement proactive support systems.

## Exploratory Data Analysis (EDA) Insights

Initial EDA revealed several compelling insights into factors influencing student outcomes:

1.  **Age at Enrollment:** The distribution of 'Age at enrollment' varies significantly across 'Dropout', 'Enrolled', and 'Graduate' categories, suggesting age is a notable factor.
2.  **Tuition Fees Up to Date:** Students who keep their tuition fees up to date show a higher propensity to graduate and a lower likelihood of dropping out.
3.  **Scholarship Holder Status:** Scholarship holders generally exhibit higher graduation rates and lower dropout rates, highlighting the positive impact of financial aid.

## Data Preprocessing

To prepare the data for the neural network, the following steps were taken:

*   **Target Encoding:** The categorical 'Target' variable ('Dropout', 'Enrolled', 'Graduate') was first `LabelEncoded` into integers and then `One-Hot Encoded` for multi-class classification compatibility with the neural network.
*   **Feature Scaling (Numerical):** Numerical features were scaled using `StandardScaler` to ensure all features contribute equally to the model's learning process.
*   **One-Hot Encoding (Categorical):** Categorical features were `OneHotEncoded` to convert them into a numerical format suitable for the neural network without implying ordinal relationships.
*   **Data Splitting:** The dataset was split into training (80%) and testing (20%) sets using `train_test_split` with stratification to maintain the target variable distribution.

## Model Architecture: Feedforward Neural Network

A Feedforward Neural Network (FNN) was constructed using TensorFlow/Keras:

*   **Input Layer:** Matches the shape of the preprocessed features (`X_train.shape[1]`).
*   **Hidden Layers:** Two `Dense` layers with `128` and `64` neurons, respectively, both using the `ReLU` activation function for non-linearity.
*   **Output Layer:** A `Dense` layer with `3` neurons (corresponding to the three target classes) and a `softmax` activation function to output probability distributions over the classes.

The model was compiled with the `adam` optimizer and `categorical_crossentropy` as the loss function, with `accuracy` as the primary evaluation metric.

## Model Performance

After training for 50 epochs, the model achieved the following performance on the test set:

*   **Test Loss:** ~2.0043
*   **Test Accuracy:** ~0.7390 (73.90%)

### Classification Report

```
              precision    recall  f1-score   support

     Dropout       0.75      0.75      0.75       284
    Enrolled       0.51      0.45      0.48       159
    Graduate       0.80      0.83      0.82       442

    accuracy                           0.74       885
   macro avg       0.69      0.68      0.68       885
weighted avg       0.73      0.74      0.73       885
```

### Confusion Matrix

(See notebook for visual confusion matrix)

### Analysis of Strengths and Weaknesses

*   **Strengths:** The model performs well in predicting 'Graduate' (F1-score: 0.82) and 'Dropout' (F1-score: 0.75) students, indicating good precision and recall for these classes.
*   **Weaknesses:** The model struggles significantly with the 'Enrolled' class (F1-score: 0.48), showing low precision (0.51) and recall (0.45). This suggests difficulty in distinguishing 'Enrolled' students from 'Dropout' or 'Graduate' students, potentially due to class imbalance or feature overlap.

## Proposed Actionable Decisions and Institutional Policies

To address the model's limitations and leverage its strengths, two key policies are proposed:

1.  **Enhanced Early Intervention Program for 'At-Risk Enrolled' Students:** Utilize model probabilities to flag 'Enrolled' students who show higher likelihoods of dropping out or graduating (misclassification risk). Implement targeted outreach, personalized support plans, and ongoing data collection to refine interventions.
2.  **Diversification of Feature Engineering and Data Collection for 'Enrolled' Status:** Invest in collecting and engineering new features that better capture the nuances of the 'Enrolled' status. This includes temporal features (e.g., changes in GPA over semesters) and engagement metrics (e.g., resource usage), which could provide more distinctive patterns for this challenging class.

## Installation and Usage

### Installation

To run this notebook, you'll need to install the following Python libraries:

```bash
pip install pandas scikit-learn tensorflow matplotlib seaborn
```

### Usage

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd <repository_name>
    ```
2.  **Ensure Dataset Availability:** Place the `ann-datatset.csv` file in the appropriate directory (or update the `dataset_path` variable in the notebook).
3.  **Run the Jupyter Notebook:** Open and run the `Artificial_Neural_Networks.ipynb` notebook in a Jupyter environment (e.g., Google Colab, Jupyter Lab).
    ```bash
    jupyter notebook Artificial_Neural_Networks.ipynb
    ```
    Follow the cells sequentially to load data, preprocess features, build the ANN, and evaluate its performance.

