import pandas as pd
import plotly.express as px
import numpy as np
from sklearn.linear_model import LinearRegression

medical_df = pd.read_csv('data/medical.csv')

non_smoker_df = medical_df[medical_df.smoker == 'no']

def rmse(targets, predictions):
    return np.sqrt(np.mean(np.square(targets - predictions)))

children = non_smoker_df.children

# Create inputs and targets
inputs = non_smoker_df[['children']]
targets = non_smoker_df['charges']

# Create and train model
model = LinearRegression().fit(inputs, targets)

# Generate targets from linear regression model
predictions = model.predict(inputs)

# Compute loss to evaluate
loss = rmse(targets, predictions)
print("RMSE loss = ", loss)

# Plot the results
fig = px.strip(non_smoker_df, x='children', y='charges', title= "Children vs. Charges")
fig.update_traces(marker_size=10)
fig.show()

print(non_smoker_df.charges.corr(non_smoker_df.children))

