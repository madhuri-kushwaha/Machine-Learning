# Import libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# sales data
X = np.array([[1], [2], [3], [4], [5]])  # months
y = np.array([2000, 3000, 5000, 7000, 10000])  # sales
# X = np.array([[1], [2], [3], [4], [5]])
# y = np.array([2, 3, 5, 7, 11,])  

# create model
model = LinearRegression()
model.fit(X, y)

#  predictions
y_pred = model.predict(X)   

# plot the data and regression line
plt.scatter(X, y, color='green', label='Actual Data')
plt.plot(X, y_pred, color='red', label='Regression')
plt.xlabel('Months')
plt.ylabel('Sales')
plt.title('Linear Regression ')
plt.legend()
plt.show()