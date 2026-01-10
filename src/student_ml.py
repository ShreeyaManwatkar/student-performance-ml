import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


data = pd.read_csv('../data/student_data.csv')
print(data)
print(data.head())
print(data.info())

X = data[["Hours_Studied", "Attendance", "Previous_Score"]]
y = data["Final_Score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#print("Training data size:", X_train.shape)
#print("Testing data size:", X_test.shape)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print(predictions)

error = mean_absolute_error(y_test, predictions)
print("Mean Absolute Error:", error)

new_student = [[6, 80, 65]]
result = model.predict(new_student)

print(result[0])
