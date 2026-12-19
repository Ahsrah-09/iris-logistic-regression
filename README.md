# Iris Flower Classification with Logistic Regression

A beginner-friendly machine learning project that classifies iris flowers into three species from four measurements, using scikit-learn's `LogisticRegression`.

## Problem

Given the sepal and petal size of an iris flower, predict its species:

- `Iris-setosa`
- `Iris-versicolor`
- `Iris-virginica`

This is a multi-class classification problem with 4 numeric features and 150 labelled samples.

## Dataset

`Iris.csv` (the classic Iris dataset by R. A. Fisher): 150 rows, 50 per species.

| Column | Description |
|---|---|
| `Id` | Row number (dropped before training) |
| `SepalLengthCm` | Sepal length in cm |
| `SepalWidthCm` | Sepal width in cm |
| `PetalLengthCm` | Petal length in cm |
| `PetalWidthCm` | Petal width in cm |
| `Species` | Target label |

The CSV is not included in this repository. Download it from [Kaggle](https://www.kaggle.com/datasets/uciml/iris) or the UCI repository and place it in the project root.

## Approach

1. Load `Iris.csv` with pandas.
2. Drop `Id` and `Species` to build the feature matrix `X` (4 columns); use `Species` as the target `Y`.
3. Create `LogisticRegression()` with default settings.
4. Train with `model.fit(X.values, Y)`.
5. Predict the species of new flowers with `model.predict(...)`.

## Sample predictions

| Sepal L | Sepal W | Petal L | Petal W | Predicted species |
|---|---|---|---|---|
| 5.1 | 3.5 | 1.4 | 0.2 | Iris-setosa |
| 7.0 | 3.2 | 4.7 | 1.4 | Iris-versicolor |
| 6.0 | 2.2 | 5.0 | 1.5 | Iris-virginica |

## Getting started

```bash
git clone https://github.com/<your-username>/iris-logistic-regression.git
cd iris-logistic-regression
pip install -r requirements.txt
jupyter notebook Machine_learning1.ipynb
```

Update the path in the notebook (`/content/Iris.csv` was used on Google Colab) to wherever your `Iris.csv` is, for example `Iris.csv`.

## Project structure

```
.
├── Machine_learning1.ipynb   # the notebook
├── README.md
├── PROJECT_REPORT.md         # detailed report
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Limitations

- The notebook trains and predicts on the same data and shows three hand-picked predictions. It has no train/test split and no accuracy, precision or recall, so the model's real performance is not measured here.
- Features are not scaled, and hyperparameters are left at their defaults.

See [PROJECT_REPORT.md](PROJECT_REPORT.md) for the full report and next steps (train/test split, cross-validation, confusion matrix).

## Tech stack

Python · pandas · NumPy · scikit-learn · seaborn · matplotlib · Jupyter / Google Colab

## License

MIT, see [LICENSE](LICENSE).
