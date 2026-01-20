import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import Dataset
data = pd.read_csv("Salary Data.csv")

# Validation and Imputation
numeric_cols = data.select_dtypes(include=[np.number]).columns

# Impute missing numeric values
data[numeric_cols] = data[numeric_cols].apply(
    lambda col: col.fillna(col.median())
)

# Feature Engineering
X = pd.get_dummies(
    data[["Age","Gender","Education Level","Job Title","Years of Experience"]],
    drop_first= True
)

x = X.values
y= data["Salary"].values.reshape(-1,1)


# ============================
# 4. TRAIN–TEST SPLIT
# ============================

# Bias
m = x.shape[0]

# Randomize data
indicies = np.arange(m)
np.random.seed(42)
np.random.shuffle(indicies)

x = x[indicies]
y = y[indicies]

# Split data
train_ratio = 0.7
train_size = int(m * train_ratio)

# Get training data
x_train = x[:train_size]
y_train = y[:train_size]

# Get testing data
x_test = x[train_size:]
y_test = y[train_size:]

# Add Biases
x_train_bias = np.c_[np.zeros((x_train.shape[0],1)), x_train].astype(float)
x_test_bias = np.c_[np.zeros((x_test.shape[0],1)), x_test].astype(float)

# Apply normal equation
def equation(x, y):
    xt = x.T
    theta = np.linalg.pinv(xt @ x) @ xt @ y
    return theta

# Train the model
theta = equation(
    x_train_bias, y_train
)

# Test
y_train_predict = x_train_bias @ theta
y_test_predict = x_test_bias @ theta

# Pass new testing data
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

plt.figure(figsize=(10,6))
plt.scatter(
    y_train, y_train_predict, 
    alpha=0.6, color='green', label='Training data')
plt.plot(
    [y_train.min(), y_train.max()],
    [y_train.min(), y_train.max()], 
    color="red", linestyle="--", label = "prediction")
plt.xlabel('Feature (first column after bias)')
plt.ylabel('Salary')
plt.legend()
plt.show()