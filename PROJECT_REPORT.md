# Project Report: Iris Species Classification using Logistic Regression

## 1. Abstract

This project builds a multi-class classifier with scikit-learn's `LogisticRegression` to predict the species of an iris flower (setosa, versicolor, virginica) from four measurements: sepal length, sepal width, petal length and petal width. The model is trained on the 150-sample Iris dataset and correctly labels three hand-picked test flowers, one per species. The notebook does not include a formal evaluation, so this report also sets out how to measure performance properly.

## 2. Introduction and objective

Classification is a core supervised-learning task. The Iris dataset is a standard first problem because it is small, clean and nearly separable. The objective is to learn the workflow of loading data, preparing features and a target, training a logistic regression model and making predictions on new samples.

## 3. Dataset

- **Source:** the Iris dataset (R. A. Fisher, 1936), loaded from `Iris.csv`
- **Size:** 150 rows, 50 per species (balanced classes)
- **Features (4):** `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`
- **Target:** `Species` with 3 classes
- **Dropped column:** `Id`, a row index with no predictive value

## 4. Methodology

| Step | What was done |
|---|---|
| Libraries | NumPy, pandas, seaborn and matplotlib imported; scikit-learn's `LogisticRegression` for the model |
| Loading | `pd.read_csv("Iris.csv")` |
| Features | `X = iris_df.drop(columns=["Id", "Species"])` |
| Target | `Y = iris_df["Species"]` |
| Model | `LogisticRegression()` with default hyperparameters |
| Training | `model.fit(X.values, Y)` on all 150 samples |
| Prediction | `model.predict([[...]])` on new feature rows |

**Why logistic regression.** It models the probability of each class from a linear combination of the features and, for more than two classes, uses a multinomial (softmax) formulation in recent scikit-learn versions. It is fast, needs little tuning and is easy to interpret, which suits this small, well-separated dataset.

## 5. Results

The trained model was tested on three feature vectors:

| Sepal L | Sepal W | Petal L | Petal W | Predicted species |
|---|---|---|---|---|
| 6.0 | 2.2 | 5.0 | 1.5 | Iris-virginica |
| 5.1 | 3.5 | 1.4 | 0.2 | Iris-setosa |
| 7.0 | 3.2 | 4.7 | 1.4 | Iris-versicolor |

The second input is the first row of the dataset (a setosa) and the third looks like a typical versicolor, and the model labels them correctly. Three predictions, one per class, show the pipeline works end to end but do not measure accuracy. The first input has a short sepal width and a moderate petal width, so it sits near the versicolor/virginica boundary; predictions there are the least certain.

## 6. Limitations

1. **No held-out evaluation.** The model is fitted on all 150 rows and never tested on unseen data, so any accuracy figure would be optimistic.
2. **No metrics.** There is no accuracy, precision, recall, F1 or confusion matrix.
3. **Very small dataset.** 150 samples from one source limit confidence in generalization.
4. **Defaults only.** No feature scaling and no hyperparameter tuning (for example regularization strength `C`).
5. **Exploratory imports unused.** seaborn and matplotlib are imported but no plots are drawn.

## 7. Future work

1. Split the data with `train_test_split(..., stratify=Y, random_state=42)` and report test accuracy.
2. Add 5-fold cross-validation for a more stable estimate.
3. Print a confusion matrix and a classification report; expect most errors between versicolor and virginica.
4. Add a pair plot or feature histograms for exploration.
5. Scale features with `StandardScaler` and tune `C` with `GridSearchCV`.
6. Compare against k-nearest neighbours, a decision tree and an SVM.
7. Save the trained model with `joblib` and wrap predictions in a small function or app.

## 8. Conclusion

The notebook demonstrates a complete, minimal logistic regression workflow and produces sensible predictions for each of the three iris species. To turn it into a reliable result, the next step is to add a stratified train/test split and report metrics on the held-out data.

## 9. Tools

Python, pandas, NumPy, scikit-learn, seaborn, matplotlib, Jupyter / Google Colab.
