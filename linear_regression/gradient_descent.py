import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import dataset
data = pd.read_csv("Salary Data.csv")

# Data validation and imputation 
# Detect numeric columns
numeric_cols = data.select_dtypes(include=[np.number]).columns

# Impute missing numeric values
data[numeric_cols] = data[numeric_cols].apply(
    lambda col: col.fillna(col.median())
)

# Feature Engineering
X = pd.get_dummies(
    data[["Age","Education Level","Job Title","Years of Experience"]],
    drop_first=True
)

x = X.values
y = data["Salary"].values.reshape(-1,1)

# Bias
m = x.shape[0]

# Get random indicies
indicies = np.arange(m)
np.random.seed(42)
np.random.shuffle(indicies)

# Assign indicies
x = x[indicies]
y = y[indicies]

# Train test ratio
train_ratio = 0.7
train_size = int(m * train_ratio)

# Get training data after split
x_train = x[:train_size]
y_train = y[:train_size]

# Get testing data after split
x_test = x[train_size:]
y_test = y[train_size:]

# Add biases 
x_train_bias = np.c_[np.zeros((x_train.shape[0],1)), x_train]
x_test_bias = np.c_[np.zeros((x_test.shape[0],1)),x_test]

# Initialize theta
theta = np.zeros((x_train_bias.shape[1], 1))

# Calculate Mean Squared Error
def MSE(x,y,theta):
    m = len(y)
    predict = x @ theta
    error = predict - y 
    loss = (1/(2*m)) * np.sum(error ** 2)
    return loss

# compute gradient
def compute_gradient(x,y,theta):
    m = len(y)
    gradient = (1/m) * x.T @ (x @ theta - y)
    return gradient

# Gradient Descent
def gradient_descent (x, y, theta, alpha= 1e-6, itrs=1000):
    cost_history = []
    for _ in range(itrs):
        grad = compute_gradient(x, y, theta)
        theta = theta - alpha * grad
        cost_history.append(MSE(x, y, theta))
    return theta, cost_history

# Train the model
theta, cost_history = gradient_descent(
    x_train_bias, y_train, theta, alpha=1e-6, itrs=2000
)

# Predictions 
y_train_predict = x_train_bias @ theta
y_test_pred = x_test_bias @ theta

print("Predictions",y_train_predict,"\nTest Prediction: ",y_test_pred)

# New data points
new_data = pd.DataFrame({
    "Age": [30],
    "Gender": ["Male"],
    "Education Level": ["Master's"],
    "Job Title": ["Data Scientist"],
    "Years of Experience": [5]
})

x_new = pd.get_dummies(
    new_data, drop_first=True
)

x_new = x_new.reindex(columns=X.columns, fill_value=0)

x_new = x_new.values.astype(float)
x_new_bias = np.c_[np.ones((x_new.shape[0],1)), x_new].astype(float)

y_new_pred = x_new_bias @ theta
print("Predicted salary: ", y_new_pred)

plt.plot(x_train_bias[:,1], y_train, color='blue', marker='o', linestyle='', label='Training data')
plt.plot(x_train_bias[:,1], y_train_predict, color='red', label='Regression line')
plt.plot(x_test_bias[:,1], y_test, color='green', marker='x', linestyle='', label='Testing data')
plt.plot(x_test_bias[:,1], y_test_pred, color='orange', label='Test predictions')
plt.plot(x_new_bias[:,1], y_new_pred, color='purple', marker='*', markersize=15, label='New prediction')
plt.xlabel('Feature (first column after bias)')
plt.ylabel('Salary')
plt.show()