# Medical Charges - Linear Regression

This project explores linear regression modeling using the **Medical Cost Personal Dataset**.
The goal is to understand how different features like BMI, region, gender, and smoking status influence medical charges, and to evaluate model performance.

## Learnings
- How to conduct data exploration and what to look for
- Finding out correlation between two variables
- Constructing a **multifeature linear regression** model from scratch including:
    - Feature scaling
    - One-hot encoding
    - Binary encoding for categorical variables
- Evaluating model accuracy with **RMSE**
- Splitting data into training and testing set
- Removing features from model when their weight is insignificant to reduce noise
- Observing how different groups (smokers vs. non-smokers) affrect model predictions
- Working with `Pandas`, `NumPy` and `Skikit-Learn`

## Project Goals
- Build a linear regression model to predict medical charges
- Preprocess data using:
  - Standard scaling for numeric features
  - One-hot encoding for categorical features
  - Binary encoding for smoker and gender
- Compare:
  - A **single model** trained on the full dataset
  - **Two separate models**: one for smokers and one for non-smokers
- Analyze weights (coefficients) to understand feature importance
- Evaluate model loss using **RMSE**

## Methods

### 1. Data Processing
- Columns used:
  - Numeric: `age`, `bmi`, `children`
  - Binary: `smoker_code`, `sex_code`
  - One-hot: `northeast`, `northwest`, `southeast`, `southwest`
- Scaling: `StandardScaler` applied to numeric features
- Full input matrix constructed by concatenating scaled numeric + categorical vectors

### 2. Model Training
- Models trained using `sklearn.linear_model.LinearRegression`
- Performed:
  - Full dataset model
  - Non-smoker–only model
  - Smoker–only model

### 3. Evaluation
- Loss metric:
    `RMSE = sqrt(mean((targets - predictions)^2))`
- Compared training vs. test RMSE
- Examined learned weights for interpretability

## Findings (Summary)
- Smoking contributes the largest weight by a significant margin
- Splitting into smoker/non-smoker models slightly reduces RMSE
    - Combined model RMSE = 6565
    - Non-smoker model RMSE = 6179
    - Smokers model RMSE = 6228
- A manual smoker split resembles a **single decision-tree split**, but the final models remain **pure linear regressors**, not actual decision trees
- Proper scaling and feature construction are essential for correct predictions

## Dependencies

```bash
python3 -m venv venv
source venv/bin/activate
pip install seaborn matplotlib plotly numpy pandas scikit-learn
```

## How to Run
```bash
git clone
python3 main.py
```
