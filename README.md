# Linear vs Ridge vs Lasso Regression

This project compares three regression techniques on the **Diabetes dataset** provided by `scikit-learn`:

* **Linear Regression**
* **Ridge Regression**
* **Lasso Regression**

The models are evaluated using **Mean Squared Error (MSE)** and **R² Score**. Ridge and Lasso regression use **GridSearchCV** to find the best regularization parameter (`alpha`).

## 📌 Project Overview

The program performs the following steps:

1. Loads the Diabetes dataset from `scikit-learn`.
2. Separates the input features and target variable.
3. Splits the data into training and testing sets.
4. Trains a Linear Regression model.
5. Trains Ridge Regression with multiple `alpha` values.
6. Uses 5-fold cross-validation to find the best Ridge `alpha`.
7. Trains Lasso Regression with multiple `alpha` values.
8. Uses 5-fold cross-validation to find the best Lasso `alpha`.
9. Evaluates all models using:

   * Mean Squared Error (MSE)
   * R² Score
10. Displays a model performance comparison table.
11. Identifies the best model based on MSE and R².
12. Generates graphs comparing the models.

## 🧠 Regression Models

### 1. Linear Regression

Linear Regression is a basic supervised learning algorithm that models the relationship between independent variables and a continuous target variable.

The model attempts to minimize the sum of squared errors:

```text id="8fj2e5"
Minimize:

Σ(yᵢ - ŷᵢ)²
```

In this project:

```python id="j5o7ep"
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
```

Linear Regression does not apply regularization.

---

### 2. Ridge Regression

Ridge Regression adds an **L2 regularization penalty** to the linear regression objective.

Conceptually:

```text id="q6b1z7"
Loss = MSE + α × Σ(coefficient²)
```

The `alpha` parameter controls the strength of regularization.

The project tests:

```text id="zv5x5d"
α = 0.01
α = 0.1
α = 1
α = 10
α = 100
```

Ridge Regression generally reduces the magnitude of coefficients without forcing them exactly to zero.

The best `alpha` is selected using `GridSearchCV`.

---

### 3. Lasso Regression

Lasso Regression uses **L1 regularization**.

Conceptually:

```text id="h9i5ct"
Loss = MSE + α × Σ|coefficient|
```

L1 regularization can force some coefficients to exactly zero, making Lasso useful for feature selection.

The same `alpha` values are tested:

```text id="0jy1zy"
α = 0.01
α = 0.1
α = 1
α = 10
α = 100
```

The best value is selected using 5-fold cross-validation.

## 📊 Dataset

The project uses the **Diabetes dataset** included in `scikit-learn`.

It contains medical measurements for diabetes progression prediction.

The dataset can be loaded using:

```python id="n2zqmb"
from sklearn.datasets import load_diabetes

diabetes = load_diabetes()

X = diabetes.data
y = diabetes.target
```

The dataset contains:

* **442 samples**
* **10 numerical features**
* A continuous target variable representing a quantitative measure of disease progression.

## 🔀 Train-Test Split

The dataset is divided into:

* **80% training data**
* **20% testing data**

using:

```python id="j8w7pj"
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

The `random_state=42` parameter ensures that the split can be reproduced.

## 🔎 Hyperparameter Tuning

Ridge and Lasso require a regularization parameter called `alpha`.

Instead of manually choosing the best value, the project uses `GridSearchCV`.

### Ridge Parameters

```python id="8k1b5h"
ridge_parameters = {
    "alpha": [0.01, 0.1, 1, 10, 100]
}
```

### Lasso Parameters

```python id="s6d6cs"
lasso_parameters = {
    "alpha": [0.01, 0.1, 1, 10, 100]
}
```

Both models use:

```python id="lq2z4m"
cv=5
```

This means **5-fold cross-validation** is used to evaluate the different parameter values.

The best parameter can be accessed using:

```python id="0x5r9g"
ridge_cv.best_params_
```

and:

```python id="l7s5sy"
lasso_cv.best_params_
```

## 📏 Evaluation Metrics

Two metrics are used to compare model performance.

### Mean Squared Error (MSE)

MSE measures the average squared difference between the actual and predicted values.

```text id="k0x0rt"
MSE = (1/n) Σ(yᵢ - ŷᵢ)²
```

**Lower MSE is better.**

A model with a smaller MSE makes predictions that are, on average, closer to the actual values.

---

### R² Score

R² measures how much of the variation in the target variable is explained by the model.

```text id="o8b8r8"
R² = 1 - SS_res / SS_tot
```

A higher R² generally indicates better predictive performance.

For this comparison:

```text id="x9r4bb"
Higher R² → Better
Lower MSE → Better
```

## 📋 Model Comparison

The program creates a table similar to:

```text id="3c6z5k"
+--------------------+------------+---------+----------+
| Model              | Best Alpha | MSE     | R2 Score |
+--------------------+------------+---------+----------+
| Linear Regression  | -          | XXX.XXX | 0.XXX    |
| Ridge Regression   | X          | XXX.XXX | 0.XXX    |
| Lasso Regression   | X          | XXX.XXX | 0.XXX    |
+--------------------+------------+---------+----------+
```

The exact values depend on the model execution and should be taken from the program output.

## 🏆 Best Model Selection

The program automatically identifies the best model according to both metrics.

For MSE:

```python id="72d2gd"
model_names[np.argmin(mse_values)]
```

`np.argmin()` finds the model with the **lowest MSE**.

For R²:

```python id="c3r4qz"
model_names[np.argmax(r2_values)]
```

`np.argmax()` finds the model with the **highest R² Score**.

The program therefore prints:

```text id="5xv8fe"
Best Model Based on MSE:
...

Best Model Based on R2 Score:
...
```

## 📈 Visualization

The project generates two bar charts.

### MSE Comparison

The first chart compares the Mean Squared Error of:

* Linear Regression
* Ridge Regression
* Lasso Regression

The model with the shortest bar has the lowest MSE.

### R² Score Comparison

The second chart compares the R² scores of the three models.

The model with the highest bar has the highest R² score.

## 🛠️ Requirements

Install the required Python libraries:

```bash id="v9h7q1"
pip install numpy pandas matplotlib scikit-learn tabulate
```

### Libraries Used

| Library      | Purpose                                                   |
| ------------ | --------------------------------------------------------- |
| NumPy        | Numerical calculations and finding best models            |
| Pandas       | Data manipulation                                         |
| Matplotlib   | Data visualization                                        |
| Scikit-learn | Regression models, dataset, metrics, and cross-validation |
| Tabulate     | Formatting the model comparison table                     |

## ▶️ How to Run

Save the Python code as:

```text id="e9k4b1"
regression_comparison.py
```

Then run:

```bash id="4a8k5v"
python regression_comparison.py
```

## 📁 Suggested Project Structure

```text id="w7x2pl"
regression-comparison/
│
├── regression_comparison.py
├── README.md
└── requirements.txt
```

Example `requirements.txt`:

```text id="n0l2jk"
numpy
pandas
matplotlib
scikit-learn
tabulate
```

Install the dependencies using:

```bash id="7v5q3n"
pip install -r requirements.txt
```

## 📤 Expected Output

The program prints a model comparison table:

```text id="g2c6z8"
========== Model Performance Comparison ==========
```

followed by the MSE and R² Score for each model.

It then prints:

```text id="t8f1v2"
Best Model Based on MSE:
<model name>

Best Model Based on R2 Score:
<model name>
```

Finally, two graphs are displayed:

```text
MSE Comparison
R2 Score Comparison
```

## 🔍 Model Comparison

| Model             | Regularization | Main Advantage                |
| ----------------- | -------------- | ----------------------------- |
| Linear Regression | None           | Simple baseline model         |
| Ridge Regression  | L2             | Reduces coefficient magnitude |
| Lasso Regression  | L1             | Can perform feature selection |

### Linear Regression

```text
No regularization
      ↓
Fits the training data directly
      ↓
Good baseline
```

### Ridge Regression

```text
L2 Regularization
      ↓
Shrinks coefficients
      ↓
Helps control model complexity
```

### Lasso Regression

```text
L1 Regularization
      ↓
Shrinks coefficients
      ↓
Can make some coefficients zero
      ↓
Feature selection
```

## 🎯 Objective

The main objective of this project is to compare **ordinary Linear Regression** with **regularized regression techniques**.

It demonstrates how Ridge and Lasso can control model complexity and how hyperparameter tuning can be used to select an appropriate regularization strength.

## 💡 Key Learning

This project demonstrates that:

1. **Linear Regression** provides a useful baseline without regularization.
2. **Ridge Regression** uses L2 regularization to shrink coefficient values.
3. **Lasso Regression** uses L1 regularization and can eliminate some features.
4. The `alpha` parameter controls the strength of regularization.
5. `GridSearchCV` can be used to select a suitable `alpha`.
6. **MSE should be minimized**, while **R² should generally be maximized**.
7. The best model should be selected based on performance on unseen test data.

## 🚀 Possible Improvements

The project can be extended by:

* Testing a wider range of `alpha` values.
* Plotting model performance against different `alpha` values.
* Using repeated cross-validation.
* Standardizing the features explicitly before Ridge and Lasso.
* Comparing coefficient values across all features.
* Investigating which features Lasso removes.
* Adding MAE and RMSE as additional evaluation metrics.
* Comparing Elastic Net Regression with Ridge and Lasso.
* Using learning curves to study model performance.
* Performing statistical analysis of the prediction errors.

## 📜 License

This project is intended for educational purposes and for demonstrating **Linear Regression, Ridge Regression, Lasso Regression, regularization, and hyperparameter tuning**.
