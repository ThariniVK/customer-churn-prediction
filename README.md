# Customer Churn Prediction

## Project Overview

This project builds a machine learning system to predict whether a customer is likely to churn based on demographic and account information.

The project covers the complete machine learning workflow, including:

- Data cleaning
- Exploratory Data Analysis (EDA)
- Feature preparation
- Machine learning pipelines
- Hyperparameter tuning
- Model evaluation
- Feature importance and permutation importance
- Final model selection
- Streamlit deployment

The final model is a tuned Random Forest classifier packaged together with its preprocessing steps and deployed through a Streamlit web application for interactive predictions.

## Key Features

- **Customer churn prediction** using a tuned Random Forest classifier
- **Automated preprocessing** using a Scikit-learn `ColumnTransformer` and `Pipeline`
- **Numerical feature scaling** with `StandardScaler`
- **Categorical feature encoding** with `OneHotEncoder`
- **Hyperparameter tuning** using `GridSearchCV` with 5-fold cross-validation
- **Model evaluation** using accuracy, precision, recall, F1-score, confusion matrix, and Macro F1
- **Model interpretation** using Random Forest feature importance and permutation importance
- **Interactive Streamlit application** for real-time customer churn predictions
- **Estimated churn probability** displayed alongside the prediction

## Project Workflow

The project follows this workflow:

1. **Data Loading**  
   Load the customer churn dataset using Pandas.

2. **Data Cleaning**  
   Handle missing values in `InternetService` and check for duplicates and data types.

3. **Exploratory Data Analysis**  
   Analyze numerical relationships, class distribution, tenure patterns, and relationships between customer characteristics and churn.

4. **Feature Preparation**  
   Remove `CustomerID`, encode the target variable, and define the numerical and categorical features.

5. **Train-Test Split**  
   Split the dataset into training and testing sets using an 80/20 split with stratification.

6. **Preprocessing Pipeline**  
   Standardize numerical features using `StandardScaler` and encode categorical features using `OneHotEncoder`.

7. **Model Training**  
   Train Logistic Regression and Random Forest models using Scikit-learn pipelines.

8. **Hyperparameter Tuning**  
   Use `GridSearchCV` with 5-fold cross-validation and Macro F1 scoring to identify the best model configurations.

9. **Model Evaluation**  
   Evaluate model performance using accuracy, precision, recall, F1-score, confusion matrices, and Macro F1.

10. **Model Interpretation**  
    Analyze Random Forest feature importance, permutation importance, and feature-target relationships.

11. **Final Model Selection**  
    Select the tuned Random Forest as the final model based on its performance on this dataset.

12. **Deployment**  
    Save the complete preprocessing and model pipeline as `model.pkl` and use it in a Streamlit application for interactive predictions.


## Dataset

The dataset contains **1,000 customer records** with demographic and account-related information.

### Features Used

| Feature | Type | Description |
|---|---|---|
| `Age` | Numerical | Customer age |
| `Tenure` | Numerical | Number of months the customer has stayed |
| `MonthlyCharges` | Numerical | Customer's monthly charges |
| `TotalCharges` | Numerical | Customer's accumulated charges |
| `Gender` | Categorical | Customer gender |
| `ContractType` | Categorical | Customer's contract type |
| `InternetService` | Categorical | Customer's internet service type |
| `TechSupport` | Categorical | Whether the customer has technical support |

### Target Variable

`Churn` is the target variable:

- `1` = Customer churned
- `0` = Customer did not churn

### Class Distribution

The dataset is highly imbalanced:

- **883 customers (88.3%)** churned
- **117 customers (11.7%)** did not churn

Because of this imbalance, model evaluation considers Macro F1 in addition to accuracy, precision, recall, and other classification metrics.

## Exploratory Data Analysis

Several patterns were identified during exploratory analysis:

### Correlation Analysis

- `Tenure` and `TotalCharges` showed a strong positive correlation of approximately **0.89**.
- `MonthlyCharges` and `TotalCharges` showed a moderate positive correlation of approximately **0.30**.
- `Age` showed relatively weak correlations with the other numerical variables.
- `CustomerID` did not provide meaningful behavioural information and was removed before modelling.

### Churn and Customer Characteristics

Customers who churned had:

- A lower average tenure of approximately **17.5 months**, compared with **30.3 months** for customers who did not churn.
- Higher average monthly charges of approximately **$75.96**, compared with **$62.55** for customers who did not churn.

The average age was relatively similar between the two groups, suggesting that age may have limited predictive value in this dataset.

### Contract Type and Tech Support

Further analysis showed unusually strong relationships between `ContractType`, `TechSupport`, and `Churn`.

In particular:

- Month-to-Month customers showed very high churn proportions.
- Customers without Tech Support showed very high churn proportions.
- The combination of Contract Type and Tech Support revealed particularly strong patterns in the target variable.

These relationships were investigated further when interpreting the unusually strong Random Forest performance.

## Machine Learning

### Feature Preparation

`CustomerID` was removed because it is an identifier rather than a meaningful predictive feature.

The model uses the following numerical features:

- `Age`
- `Tenure`
- `MonthlyCharges`
- `TotalCharges`

The categorical features are:

- `Gender`
- `ContractType`
- `InternetService`
- `TechSupport`

The target variable, `Churn`, was encoded as:

- `1` = Churn
- `0` = No Churn

### Train-Test Split

The dataset was divided into:

- **80% training data**
- **20% test data**

The split used `stratify=y` to preserve the class distribution between the training and test sets.

### Preprocessing Pipeline

A Scikit-learn `ColumnTransformer` was used to apply different preprocessing steps to numerical and categorical features.

#### Numerical Features

Numerical features were standardized using `StandardScaler`.

#### Categorical Features

Categorical features were transformed using `OneHotEncoder` with `handle_unknown="ignore"`.

The preprocessing steps were combined with each machine learning model using a Scikit-learn `Pipeline`.

This ensures that the same preprocessing workflow is applied consistently during both training and prediction.


## Model Training and Hyperparameter Tuning

Two machine learning models were evaluated:

- Logistic Regression
- Random Forest

### Logistic Regression

Logistic Regression was used as a baseline model.

`GridSearchCV` was used to tune the regularization parameter `C` using:

- 5-fold cross-validation
- Macro F1 scoring

The best configuration used:

```text
C = 100
```



## Model Interpretation and Results

The Random Forest showed exceptionally strong performance on this dataset.

To better understand the result, several interpretation techniques were used.

### Feature Importance

Random Forest feature importance identified several influential features, including:

- `Tenure`
- `ContractType`
- `MonthlyCharges`
- `TotalCharges`
- `TechSupport`

These importance values indicate which features were useful to the model when making predictions. They should not be interpreted as evidence that a feature directly causes churn.

### Permutation Importance

Permutation importance was also calculated to provide a complementary view of feature usefulness.

The analysis showed that `TechSupport`, `ContractType`, and `Tenure` had particularly strong importance values.

Permutation importance works by shuffling a feature and measuring how much model performance changes. A larger performance decrease suggests that the model relied more heavily on that feature.

### Investigating the Perfect Performance

The Random Forest achieved a Cross-validation Macro F1 and test Macro F1 of **1.00**, which is unusually strong.

Rather than assuming that this represented perfect real-world performance, the relationships between important features and the target were investigated further.

The analysis found unusually strong relationships between:

- `ContractType` and `Churn`
- `TechSupport` and `Churn`
- `Tenure` and `Churn`

The combination of `ContractType` and `TechSupport` also showed particularly strong patterns in the target variable.

These relationships may help explain why the Random Forest was able to separate the churn classes so effectively on this dataset.

### Important Limitation

The perfect performance should be interpreted in the context of this specific dataset and should not be assumed to represent perfect performance on unseen real-world customer data.

Further validation using an external dataset would be useful before relying on the model for real-world business decisions.

## Streamlit Deployment

The final trained Random Forest pipeline was saved using Joblib:

```python
joblib.dump(final_model, "model.pkl")
```


## Project Structure

```text
customer-churn-prediction-main/
│
├─- app.py
├── customer_churn_data.csv
├── model.pkl
├── churn_eda.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository and navigate to the project directory:

```bash
git clone <your-github-repository-url>
cd customer-churn-prediction
```


## Limitations

- The dataset is relatively small, containing 1,000 customer records.
- The target variable is highly imbalanced, with 88.3% of customers belonging to the churn class.
- The Random Forest achieved perfect performance on the test set, which may not generalize to real-world customer data.
- The dataset contains unusually strong relationships between several features and the target variable.
- The estimated churn probability should be treated as a model estimate rather than a calibrated probability of future customer behaviour.
- The model has not been validated on an independent external dataset.

## Future Improvements

Potential improvements include:

- Evaluate the model on a larger and independent dataset.
- Investigate class-weighting and resampling techniques such as SMOTE.
- Evaluate probability calibration before using churn probabilities for business decisions.
- Perform additional model validation to assess generalization.
- Explore additional customer behavioural and service-related features.
- Monitor model performance after deployment if new customer data becomes available.


## Potential Churn Reduction Strategies

The model can be used not only to identify customers at higher churn risk, but also to help identify areas where customer retention strategies could be investigated.

Based on the patterns observed in this dataset, potential strategies include:

### 1. Focus on Month-to-Month Customers

Month-to-Month customers showed substantially higher churn proportions than customers on longer contracts.

A company could investigate whether offering suitable incentives for longer-term contracts, such as discounts or additional benefits, could improve customer retention.

### 2. Provide Proactive Support

Customers without Tech Support showed substantially higher churn proportions in this dataset.

The company could investigate whether proactive technical assistance, improved support availability, or targeted support offers could improve customer satisfaction and retention.

### 3. Monitor Newer Customers

Customers with shorter tenure were more likely to churn in this dataset.

This suggests that early-stage customers could be monitored more closely. A company could consider onboarding programs, early customer check-ins, or targeted engagement during the first months of the customer relationship.

### 4. Investigate High Monthly Charges

Customers who churned had higher average monthly charges than customers who did not churn.

The company could investigate whether high charges are associated with dissatisfaction or perceived lack of value and consider targeted pricing reviews or alternative service plans.

### 5. Use the Model for Targeted Retention

The Streamlit application could be extended into a customer retention workflow.

For example:

```text
Customer data
     |
     v
Churn prediction
     |
     v
High-risk customer?
     |
     v
Targeted retention action
     |
     v
Monitor customer outcome
```

## Streamlit Application

The project includes an interactive Streamlit application that allows users to enter customer information and receive a churn prediction with an estimated churn probability.

![Customer Churn Prediction App](app_screenshot.png)