import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.linear_model import LinearRegression

medical_df = pd.read_csv('data/medical.csv')

non_smoker_df = medical_df[medical_df.smoker == 'no']
# sns.scatterplot(data=non_smoker_df, x='age', y='charges', alpha=0.7, s=15)
# plt.title('Age vs. Charges')
# plt.show()

def estimate_charges(age, w, b):
    return w * age + b

def rmse(targets, predictions):
    return np.sqrt(np.mean(np.square(targets - predictions)))

ages = non_smoker_df.age
# target = non_smoker_df.charges
# predictions = estimate_charges(ages, 300, -3000)
# plt.plot(ages, predictions, 'r')
# plt.scatter(ages, target, s=8)
# plt.xlabel('Age')
# plt.ylabel(['Estimate', 'Actual'])
# plt.show()

# try_parameters(300, -1000)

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


# Model with SGDRegressor

# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(inputs)

# # Create model
# model = SGDRegressor(
#     max_iter=10000,
#     learning_rate='optimal',
#     tol=1e-3
# )

# # Teach the model
# model.fit(X_scaled, targets)

# # Generate targets from linear regression model
# predictions = model.predict(X_scaled)

# order = ages.argsort()

# # plt.plot(ages, predictions, 'r')
# plt.plot(ages.iloc[order], predictions[order], 'r')
# plt.scatter(ages, targets, s=8)
# plt.xlabel('Age')
# plt.ylabel('Charges')
# plt.show()

