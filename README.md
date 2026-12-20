# CreditWise – Loan Approval Prediction

A machine learning mini-project that predicts whether a loan application is likely to be approved based on applicant demographics, income, credit profile, existing financial commitments, and loan details.

The project explores and compares three classification algorithms — **Logistic Regression, Gaussian Naive Bayes, and K-Nearest Neighbors (KNN)** — and then evaluates the effect of additional financial feature engineering.

---

## Project Overview

Loan approval decisions involve several factors, including an applicant's income, credit score, existing loans, savings, debt-to-income ratio, and requested loan amount. Analysing these factors can help identify patterns associated with loan approval.

**CreditWise – Loan Approval Prediction** uses historical applicant data to train classification models that predict the `Loan_Approved` outcome. The notebook follows a typical machine learning workflow: data inspection, missing-value treatment, exploratory data analysis, categorical encoding, feature scaling, model training, and evaluation.

| Project detail | Description |
|---|---|
| Project name | CreditWise – Loan Approval Prediction |
| Project type | Supervised Machine Learning |
| Problem type | Binary Classification |
| Target variable | `Loan_Approved` |
| Dataset | 1,000 records, 20 columns |
| Algorithms | Logistic Regression, Gaussian Naive Bayes, KNN |

## Objectives

- Analyse applicant information and understand factors related to loan approval.
- Identify and handle missing values.
- Explore numerical and categorical features through visualizations.
- Convert categorical variables into machine-readable numerical features.
- Train and compare multiple classification algorithms.
- Evaluate models using accuracy, precision, recall, F1-score, and confusion matrices.
- Create additional financial features and examine their effect on model performance.

## Dataset

**File:** `loan_approval_data.csv`

The dataset contains 1,000 applicant records and 20 columns, including the target variable.

### Feature Description

| Feature | Description |
|---|---|
| `Applicant_ID` | Unique applicant identifier |
| `Applicant_Income` | Income of the primary applicant |
| `Coapplicant_Income` | Income of the co-applicant |
| `Employment_Status` | Applicant's employment status |
| `Age` | Applicant's age |
| `Marital_Status` | Marital status |
| `Dependents` | Number of dependents |
| `Credit_Score` | Applicant's credit score |
| `Existing_Loans` | Number of existing loans |
| `DTI_Ratio` | Debt-to-income ratio |
| `Savings` | Applicant's savings |
| `Collateral_Value` | Value of the collateral |
| `Loan_Amount` | Requested loan amount |
| `Loan_Term` | Loan repayment term |
| `Loan_Purpose` | Purpose of the loan |
| `Property_Area` | Location category of the property |
| `Education_Level` | Applicant's education level |
| `Gender` | Applicant's gender |
| `Employer_Category` | Category of the applicant's employer |
| `Loan_Approved` | Target: whether the loan was approved (`Yes` or `No`) |

The dataset contains missing values. The notebook uses mean imputation for numerical columns and most-frequent imputation for categorical columns.

> **Data preparation note:** The notebook applies categorical imputation to all object-type columns, including `Loan_Approved`. This means missing target values are filled with the most frequent target category. For a production-quality evaluation, missing target labels should generally be excluded rather than imputed, and imputation should be fitted only on the training data to avoid data leakage.

## Technologies and Libraries

- **Python** – Programming language
- **Jupyter Notebook** – Development environment
- **Pandas** – Data loading and manipulation
- **NumPy** – Numerical operations
- **Matplotlib** – Data visualization
- **Seaborn** – Statistical visualization
- **Scikit-learn** – Preprocessing, model training, and evaluation

## Project Workflow

### 1. Data Loading and Initial Inspection

- Load the CSV dataset using Pandas.
- Inspect sample records, dataset dimensions, and column data types.
- Check missing values and duplicate records.
- Generate descriptive statistics to understand numerical features.

### 2. Missing-Value Handling

The notebook separates numerical and categorical columns and applies:

- **Mean imputation:** Replaces missing numerical values with the column mean.
- **Most-frequent imputation:** Replaces missing categorical values with the most common category.

### 3. Exploratory Data Analysis (EDA)

The notebook explores the dataset through visualizations, including:

- Loan approval distribution.
- Gender and education-level distribution.
- Applicant and co-applicant income distributions.
- Box plots comparing approved and rejected applications across income, credit score, DTI ratio, savings, age, and loan amount.
- Credit score and applicant income distributions grouped by loan approval status.
- Correlation matrix and heatmap to examine relationships between numerical variables.

### 4. Data Preprocessing and Encoding

- Remove `Applicant_ID`, as it is an identifier rather than a meaningful predictive feature.
- Apply **Label Encoding** to `Education_Level` and the target variable `Loan_Approved`.
- Apply **One-Hot Encoding** to nominal categorical features, including employment status, marital status, loan purpose, property area, gender, and employer category.
- Combine the encoded features with the remaining numerical columns.

### 5. Train-Test Split and Feature Scaling

- Separate the independent variables (`X`) and target (`Y`).
- Split the dataset into training and testing sets using an 80:20 ratio.
- Use `random_state=42` for reproducibility.
- Apply `StandardScaler` to the training and testing features in the initial model-comparison stage.

### 6. Classification Models

The notebook trains and evaluates three algorithms.

**Logistic Regression**

A classification algorithm that estimates the probability of an application belonging to a particular class — approved or not approved.

**Gaussian Naive Bayes**

A probabilistic classification algorithm based on Bayes' theorem, using the assumption that features follow Gaussian distributions within each class.

**K-Nearest Neighbors (KNN)**

A distance-based algorithm that predicts the class of an applicant using the classes of nearby training examples. The notebook uses `n_neighbors=9`.

### 7. Model Evaluation

The models are evaluated using:

- **Accuracy:** Overall proportion of correct predictions.
- **Precision:** Proportion of predicted approvals that are actually approvals.
- **Recall:** Proportion of actual approvals correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **Confusion Matrix:** Shows correct and incorrect predictions for each class.

### 8. Feature Engineering

The notebook creates additional financial features to represent applicant affordability and financial position:

| Engineered feature | Calculation |
|---|---|
| `Total_Income` | `Applicant_Income + Coapplicant_Income` |
| `EMI_to_Income` | `Loan_Amount / (Total_Income + 1)` |
| `Saving_to_Loan` | `Savings / (Loan_Amount + 1)` |
| `CollateralCoverage` | `Collateral_Value / (Loan_Amount + 1)` |
| `Credit_DTI` | `Credit_Score * (1 - DTI_Ratio)` |
| `Income_Per_Dependent` | `Total_Income / (Dependents + 1)` |
| `LoanPerMonth` | `Loan_Amount / Loan_Term` |

After creating these features, the notebook removes the original applicant and co-applicant income columns and trains Logistic Regression and Gaussian Naive Bayes again.

## Model Performance

The following results are taken from the saved notebook outputs. They represent the test-set performance on the notebook's 20% test split.

### Initial Model Comparison

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 86.50% | 78.33% | 77.05% | 77.69% |
| Gaussian Naive Bayes | 86.50% | 80.36% | 73.77% | 76.92% |
| KNN (K=9) | 76.00% | 65.85% | 44.26% | 52.94% |

### After Feature Engineering

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 85.50% | 74.24% | 80.33% | 77.17% |
| Gaussian Naive Bayes | 88.00% | 77.61% | 85.25% | 81.25% |

Based on the recorded test results, **Gaussian Naive Bayes after feature engineering** achieves the highest test accuracy (88.00%) and F1-score (81.25%) among the reported experiments.

These results are specific to the notebook's current workflow and should not be treated as evidence of real-world lending performance. In particular, the feature-engineered models are trained on unscaled features, and the notebook records a convergence warning for the second Logistic Regression model.

## Repository Structure

```text
CreditWise-Loan-Prediction/
│
├── Mini_Project_CreditWise_Loan_predictor.ipynb
├── loan_approval_data.csv
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone <repository-url>
cd CreditWise-Loan-Prediction
```

### 2. Install the required libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 4. Open the notebook

Open `Mini_Project_CreditWise_Loan_predictor.ipynb` and run the cells in sequence.

**Dataset path:** The notebook currently loads the CSV from `../Datasets/loan_approval_data.csv`. If the CSV is in the same folder as the notebook, update the loading cell to:

```python
data = pd.read_csv("loan_approval_data.csv")
```

## Future Improvements

- Use a preprocessing pipeline to fit imputers, encoders, and scalers on training data only.
- Exclude rows with missing target labels instead of imputing the target.
- Apply scaling consistently to the feature-engineered models.
- Tune model hyperparameters using cross-validation.
- Evaluate class imbalance and consider suitable resampling or class-weighting techniques.
- Add ROC-AUC and precision-recall analysis.
- Validate the model on an independent dataset.
- Build a simple interface where users can enter applicant details and receive a model prediction.

## Disclaimer

This project is developed for educational and machine learning practice purposes. Its predictions should not be used as the sole basis for real loan approval or rejection. Real lending decisions require validated models, appropriate fairness checks, regulatory compliance, and human oversight.
