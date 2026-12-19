# Iris Flower Classification: Random Forest vs Decision Tree

Classify iris flowers into three species (setosa, versicolor, virginica) from sepal and petal measurements and compare a **Random Forest** with a **Decision Tree** (entropy criterion) using scikit-learn.

## Results

Held-out test set: 30 flowers (20% split, `random_state=0`): 11 setosa, 13 versicolor, 6 virginica.

| Model | Test accuracy | Precision / recall / F1 |
|---|---|---|
| Random Forest (100 trees) | **100%** | 1.00 for every class |
| Decision Tree (entropy) | **100%** | 1.00 for every class |

Both models classify all 30 test flowers correctly, so both confusion matrices are diagonal: `[[11, 0, 0], [0, 13, 0], [0, 0, 6]]`.

**Treat the tie with care.** A 30-flower test set is too small to separate two good models, and one lucky split can score 100%. Re-running the same models on 20 different random splits (extra check, not in the notebook):

| Model | Mean accuracy | Lowest | Splits with 100% |
|---|---|---|---|
| Random Forest | 95.7% | 86.7% | 6 of 20 |
| Decision Tree | 94.5% | 83.3% | 3 of 20 |

The Random Forest scored higher on 6 splits, the Decision Tree on 2, and they tied on 12. Repeated 5-fold cross-validation (10 repeats) gives 95.3% for the Random Forest and 94.3% for the Decision Tree. So the Random Forest is slightly better and steadier, as expected, but the real accuracy of both is about 95%, not 100%.

**What drives the predictions:** petal length and petal width carry about 86% to 99% of the importance (Random Forest: petal length 43%, petal width 43%, sepal length 11%, sepal width 3%). Setosa is separable from the other two by petal size alone; versicolor and virginica overlap slightly, which is where any errors occur.

The multi-split and cross-validation figures, feature importances and the 100% claim's caveat come from re-running the notebook's code, not from the notebook itself.

## Dataset

scikit-learn's built-in Iris dataset (`load_iris()`): 150 flowers, 50 per species, 4 numeric features, no missing values and no download needed.

| Feature | Description |
|---|---|
| sepal length, sepal width | In cm |
| petal length, petal width | In cm |
| target | 0 = setosa, 1 = versicolor, 2 = virginica |

## Approach

1. Load the dataset into a DataFrame and add a readable `Species` column.
2. Split 80/20: 120 training and 30 test rows.
3. Train `RandomForestClassifier(n_estimators=100, random_state=42)`.
4. Train `DecisionTreeClassifier(criterion="entropy", random_state=42)`.
5. Compare accuracy, classification reports and confusion matrices.

## Getting started

```bash
git clone https://github.com/<your-username>/iris-random-forest-vs-decision-tree.git
cd iris-random-forest-vs-decision-tree
pip install -r requirements.txt
jupyter notebook Machine_learning9.ipynb
```

## Project structure

```
.
├── Machine_learning9.ipynb
├── Project_Report.pdf
├── assets/
│   ├── confusion_matrices.png
│   └── feature_importance.png
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Known issues in the original notebook

- **Perfect scores on only 30 test flowers** are presented without any caveat or cross-validation.
- The training split uses `random_state=0`, but the models use `random_state=42`; neither choice is explained.
- The tree is unpruned, so it fits the training data perfectly (depth 5, 9 leaves).
- Unused imports (breast cancer, logistic regression) from an earlier notebook, and a repeated `train_test_split` import.

## Limitations

- Iris is a small, clean, well-separated dataset, so it says little about performance on harder problems.
- One split and a 30-row test set cannot rank two models reliably.

## Tech stack

Python · pandas · NumPy · scikit-learn · seaborn · matplotlib · Jupyter / Google Colab

## License

MIT, see [LICENSE](LICENSE).
