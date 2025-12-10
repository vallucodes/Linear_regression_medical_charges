import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

medical_df = pd.read_csv('data/medical.csv')

def rmse(targets, predictions):
    return np.sqrt(np.mean(np.square(targets - predictions)))

smoker_codes = {'no': 0, 'yes': 1}
medical_df['smoker_code'] = medical_df.smoker.map(smoker_codes)

sex_codes = {'male': 0, 'female': 1}
medical_df['sex_code'] = medical_df.sex.map(sex_codes)

print(medical_df.charges.corr(medical_df.sex_code))

# Create inputs and targets
inputs = medical_df[['age', 'bmi', 'children', 'smoker_code', 'sex_code']]
targets = medical_df['charges']

# Create and train model
model = LinearRegression().fit(inputs, targets)

# Generate targets from linear regression model
predictions = model.predict(inputs)

# Compute loss to evaluate
loss = rmse(targets, predictions)
print("RMSE loss = ", loss)

