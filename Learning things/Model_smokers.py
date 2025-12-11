import pandas as pd
import numpy as np
from sklearn import preprocessing
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

np.set_printoptions(precision=1)
pd.set_option('display.precision', 0)

medical_df = pd.read_csv('data/medical.csv')

def rmse(targets, predictions):
    return np.sqrt(np.mean(np.square(targets - predictions)))

# Use data only with smokers
smoker_df = medical_df[medical_df.smoker == 'yes'].copy()

# Encode males as 0 and females as 1
sex_codes = {'male': 0, 'female': 1}
smoker_df['sex_code'] = smoker_df.sex.map(sex_codes)

# Standart scale numeric data
numeric_cols = ['age', 'bmi', 'children']
scaler = StandardScaler()
scaled_inputs = scaler.fit_transform(smoker_df[numeric_cols])

# Create inputs and targets
inputs = scaled_inputs
targets = smoker_df['charges']

# Split into train and test data
inputs_train, inputs_test, targets_train, targets_test = train_test_split(inputs, targets, test_size=0.1, random_state=1)

# Create and train model
model = LinearRegression().fit(inputs_train, targets_train)

# Generate targets from linear regression model
predictions = model.predict(inputs_test)

# Compute loss to evaluate
loss = rmse(targets_test, predictions)
print("RMSE loss = ", round(loss, 0))

# Model coefs
input_cols = np.array(['age', 'bmi', 'children'])

# Print features and coefficients
weights_df = pd.DataFrame({
    'feature': input_cols,
    'weight': model.coef_
})
print("\n", weights_df.sort_values('weight', ascending=False))

# Test with single example
example_data = {
    'age': 28,
    'bmi': 30,
    'children': 2
}
print("\nSample datapoint:")
for k, v in example_data.items():
    print(f"  {k}: {v}")

# Convert to DataFrame for scaler
single_df = pd.DataFrame([example_data], columns=numeric_cols)

# Scale numeric features
single_scaled = scaler.transform(single_df)

# Final input array for prediction
single_input = single_scaled.reshape(1, -1)

# Predict
predicted_charge = model.predict(single_input)
print("\nCharges for sample datapoint:", round(predicted_charge[0], 0), "\n")

