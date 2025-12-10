import pandas as pd
import plotly.express as px
import numpy as np
from sklearn.linear_model import LinearRegression

medical_df = pd.read_csv('data/medical.csv')

def rmse(targets, predictions):
    return np.sqrt(np.mean(np.square(targets - predictions)))

non_smoker_df = medical_df[medical_df.smoker == 'no']

# Create inputs and targets
inputs = non_smoker_df[['age', 'bmi']]
targets = non_smoker_df['charges']

# Create and train model
model = LinearRegression().fit(inputs, targets)

# Generate targets from linear regression model
predictions = model.predict(inputs)

# Compute loss to evaluate
loss = rmse(targets, predictions)
print("RMSE loss = ", loss)

# Print 2D data
fig = px.scatter(non_smoker_df, x='bmi', y='charges', title='BMI vs. Charges')
fig.update_traces(marker_size=5)
fig.show()

# Print 3D data
fig = px.scatter_3d(non_smoker_df, x='age', y='bmi', z='charges')
fig.update_traces(marker_size=3, marker_opacity=0.5)
fig.show()

print(non_smoker_df.charges.corr(non_smoker_df.bmi))

# BMI has weak correlation so there is no improvement in the model
