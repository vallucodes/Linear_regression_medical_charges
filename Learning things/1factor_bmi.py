import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

medical_df = pd.read_csv('data/medical.csv')

def rmse(targets, predictions):
    return np.sqrt(np.mean(np.square(targets - predictions)))

bmis = medical_df.bmi

# Create inputs and targets
inputs = medical_df[['bmi']]
targets = medical_df['charges']

# Create and train model
model = LinearRegression().fit(inputs, targets)

# Generate targets from linear regression model
predictions = model.predict(inputs)

# Compute loss to evaluate
loss = rmse(targets, predictions)
print("RMSE loss = ", loss)

# Plot the results
plt.plot(bmis, predictions, 'r')
plt.scatter(bmis, targets, s=8)
plt.xlabel('BMI')
plt.ylabel('Charges')
plt.show()

# BMI has weak correlation so the loss is big
