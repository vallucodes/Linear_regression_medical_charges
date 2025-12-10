import pandas as pd
import numpy as np
from sklearn import preprocessing
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

np.set_printoptions(precision=3)

medical_df = pd.read_csv('data/medical.csv')

def rmse(targets, predictions):
    return np.sqrt(np.mean(np.square(targets - predictions)))

# Encode regions with OneHot
enc = preprocessing.OneHotEncoder()
enc.fit(medical_df[['region']])
one_hot = enc.transform(medical_df[['region']]).toarray()
medical_df[['northeast', 'northwest', 'southeast', 'southwest']] = one_hot

# Encode smokers into 0 and 1
smoker_codes = {'no': 0, 'yes': 1}
medical_df['smoker_code'] = medical_df.smoker.map(smoker_codes)

# Encode genders into 0 and 1
sex_codes = {'male': 0, 'female': 1}
medical_df['sex_code'] = medical_df.sex.map(sex_codes)

# Standart scale numeric data
numeric_cols = ['age', 'bmi', 'children']
scaler = StandardScaler()
scaled_inputs = scaler.fit_transform(medical_df[numeric_cols])

# Exctract categorical data under own variable
categorical_cols = ['smoker_code', 'sex_code', 'northeast', 'northwest', 'southeast', 'southwest']
categorical_data = medical_df[categorical_cols].values

# Create inputs and targets
inputs = np.concatenate((scaled_inputs, categorical_data), axis=1)
targets = medical_df['charges']

# Train test split
inputs_train, inputs_test, targets_train, targets_test = train_test_split(inputs, targets, test_size=0.1, random_state=1)

# Create and train model
model = LinearRegression().fit(inputs_train, targets_train)

# Generate targets from linear regression model
predictions_test = model.predict(inputs_test)

# Compute loss to evaluate
loss = rmse(targets_test, predictions_test)
print("\nTest loss = ", loss)

# Model coefs
input_cols = np.array(['age', 'bmi', 'children', 'smoker_code', 'sex_code', 'northeast', 'northwest', 'southeast', 'southwest'])

# Print features and coefficients
weights_df = pd.DataFrame({
    'feature': input_cols,
    'weight': model.coef_
})
print("\n", weights_df.sort_values('weight', ascending=False))

# Test with single example
single_df = pd.DataFrame([[28, 30, 2]], columns=numeric_cols)
single_scaled = scaler.transform(single_df)
single_input = np.concatenate((
    single_scaled[0],
    np.array([1, 0, 0, 1, 0, 0])
))
single_input = single_input.reshape(1, -1)
print("\nSingle test prediction = ", model.predict(single_input), "\n")
