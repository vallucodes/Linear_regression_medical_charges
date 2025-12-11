# Medical Charges - Linear Regression

This project explores linear regression modeling using the **Medical Cost Personal Dataset**.
The goal is to understand how different features like BMI, region, gender, and smoking status influence medical charges, and to evaluate model performance.

## Medical Charges Plots

### Non-smokers, RMSE = 6179
![Non-smokers](imgs/non-smokers.png)

### Smokers, Non-obese, RMSE = 4388
- Age fixed
![Smokers, Non-obese, Age fixed](imgs/smokers,non-obese,age_fixed.png)
- BMI fixed
![Smokers, Non-obese, BMI fixed](imgs/smokers,non-obese,bmi_fixed.png)

### Smokers, Obese, RMSE = 5263
- Age fixed
![Smokers, Obese, Age fixed](imgs/smokers,obese,age_fixed.png)
- BMI fixed
![Smokers, Obese, BMI fixed](imgs/smokers,obese,bmi_fixed.png)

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
- Observing how different groups (smokers vs. non-smokers) affect model predictions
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
  - Non-smoker–only model
  - Smoker–only, bmi > 30 model
  - Smoker–only, bmi <= 30 model

### 3. Evaluation
- Loss metric:
    `RMSE = sqrt(mean((targets - predictions)^2))`
- Compared training vs. test RMSE
- Examined learned weights for interpretability

## Findings (Summary)
- Smoking contributes the largest weight by a significant margin
- Keeping only `age`, `bmi`, `children` features in smokers model and `age`, `children` only in non-smoker model. Other features were classified as noise with no meaningful correlation
- Splitting into smoker/non-smoker models slightly reduces RMSE

    | Model Type | RMSE |
    |------------|------|
    | Combined model |   6565 |
    | Non-smokers model | 6179 |
    | Smokers model |    6228 |

- Splitting smokers into obese/non-obese models (cutoff at 30 bmi) explains two clusters

    | Model Type | RMSE |
    |------------|------|
    | Smokers model |  6228 |
    | Smokers, Non-obese model | 4388 |
    | Smokers, Obese model |     5263 |

- Manual splits resembles a **single decision-tree split**, but the final models remain **pure linear regressors**
- Splitting into three separate models makes more accurate predictions
- Scaling and feature construction are essential for correct predictions
- Age relationship with charges looks curved so probably logarithmic model would explain better

## Dependencies

```bash
python3 -m venv venv
source venv/bin/activate
pip install seaborn matplotlib plotly numpy pandas scikit-learn
```

## How to Run
```bash
git clone https://github.com/vallucodes/Linear_regression_medical_charges.git
cd Linear_regression_medical_charges

python3 data_exploration.py

python3 Model_non-smokers.py
python3 Model_smokers.py
python3 Model_smokers_non-obese.py
python3 Model_smokers_obese.py
```
