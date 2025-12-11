import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

np.set_printoptions(precision=1)
pd.set_option('display.precision', 0)

medical_df = pd.read_csv('data/medical.csv')

def rmse(targets, predictions):
    return np.sqrt(np.mean(np.square(targets - predictions)))

# Consider only non-smokers
non_smoker_df = medical_df[medical_df.smoker == 'no'].copy()

# Standart scale numeric data
numeric_cols = ['age', 'children']
scaler = StandardScaler()
scaled_inputs = scaler.fit_transform(non_smoker_df[numeric_cols])

# Create inputs and targets
inputs = scaled_inputs
targets = non_smoker_df['charges']

# Split into training and test data
inputs_train, inputs_test, targets_train, targets_test = train_test_split(inputs, targets, test_size=0.2, random_state=1)

# Create and train model
model = LinearRegression().fit(inputs_train, targets_train)

# Generate targets from linear regression model with test group
predictions_test = model.predict(inputs_test)

# Compute loss to evaluate based on test group
loss = rmse(targets_test, predictions_test)
print("RMSE loss = ", round(loss, 0))

# Model coefs
input_cols = np.array(['age', 'children'])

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

# Plot
age_range = np.linspace(non_smoker_df.age.min(), non_smoker_df.age.max(), 100)
fixed_children = non_smoker_df.children.mean()

plot_data = pd.DataFrame({
    'age': age_range,
    'children': fixed_children
})

plot_scaled = scaler.transform(plot_data)
plot_predictions = model.predict(plot_scaled)

plt.figure(figsize=(12, 6))
plt.plot(age_range, plot_predictions, 'r', linewidth=2, label=f'Predictions Children={fixed_children:.1f})')
plt.scatter(non_smoker_df.age, non_smoker_df.charges, s=10, label='Actual')
plt.xlabel('Age')
plt.ylabel('Charges')
plt.legend()
plt.title('Medical Charges vs Age, non-smokers')
plt.show()
