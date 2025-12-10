import pandas as pd
import numpy as np

data = pd.DataFrame({
    'age': [5, 10, 15, 20, 25, 30],
    'iq': [20000, 30000, 40000, 25000, 60000, 50000],
    'target': np.random.normal(0, 1, 6)
})

# print(data)

X = data.iloc[:, :-1]
y = data.iloc[:, -1]


# Split data into train and test data
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)


# Scale from 0 to 1
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(X_train)


# Scale to standard deviation
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(X_train)
