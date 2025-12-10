import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.linear_model import LinearRegression

medical_df = pd.read_csv('data/medical.csv')

non_smoker_df = medical_df[medical_df.smoker == 'yes']
# sns.scatterplot(data=non_smoker_df, x='age', y='charges', alpha=0.7, s=15)
# plt.title('Age vs. Charges')
# plt.show()

def rmse(targets, predictions):
    return np.sqrt(np.mean(np.square(targets - predictions)))

ages = non_smoker_df.age

inputs = non_smoker_df[['age']]
targets = non_smoker_df.charges

# Create and train the model
model = LinearRegression().fit(inputs, targets)

# Generate targets from linear regression model
predictions = model.predict(inputs)

# Compute loss to evaluate
loss = rmse(targets, predictions)
print("RMSE loss = ", loss)

# Plot the results
plt.plot(ages, predictions, 'r')
plt.scatter(ages, targets, s=8)
plt.xlabel('Age')
plt.ylabel('Charges')
plt.show()

