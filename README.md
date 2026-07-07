# Heart Disease Prediction — Decision Tree & Random Forest Classification

## 📌 Objective
Learn and apply tree-based models for classification: build a Decision Tree, understand and control overfitting, compare performance against a Random Forest, interpret feature importances, and validate results using cross-validation.

## 🗂️ Dataset
- **File:** `heart.csv`
- **Rows:** 1,025 patient records
- **Features:** 13 clinical attributes (age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, max heart rate, exercise-induced angina, ST depression, slope, number of major vessels, thalassemia)
- **Target:** `target` — 1 = heart disease present, 0 = no heart disease
- **Class balance:** 526 positive / 499 negative (fairly balanced)

## 🛠️ Tools & Libraries
- Python, Pandas, NumPy
- Scikit-learn (`DecisionTreeClassifier`, `RandomForestClassifier`, `cross_val_score`)
- Matplotlib (visualizations)
- Graphviz (tree structure visualization)

## 🔍 Workflow

### 1. Train a Decision Tree Classifier and visualize the tree
A baseline Decision Tree was trained on the full feature set. The tree structure was visualized two ways — with `plot_tree` (matplotlib) and `export_graphviz` (Graphviz) — to inspect how the model splits on features like chest pain type and max heart rate.

- **Full-depth tree:** Train accuracy = 1.000 | Test accuracy = 0.985 | Depth = 9

### 2. Analyze overfitting and control tree depth
`max_depth` was swept from 1 to 20 to observe the train vs. test accuracy gap.

| max_depth | Train Acc | Test Acc |
|-----------|-----------|----------|
| 1         | 0.770     | 0.722    |
| 3         | 0.845     | 0.854    |
| 5         | 0.929     | 0.873    |
| 7         | 0.991     | 0.951    |
| 9         | 1.000     | 0.985    |
| 15+       | 1.000     | 0.985    |

- Shallow trees (depth 1–2) **underfit** — too simple to capture the patterns.
- Test accuracy plateaus at **depth 9**, which was selected as the best-performing pruned depth.

### 3. Train a Random Forest and compare accuracy
| Model                       | Train Acc | Test Acc |
|------------------------------|-----------|----------|
| Decision Tree (full depth)    | 1.000     | 0.985    |
| Decision Tree (depth = 9)     | 1.000     | 0.985    |
| **Random Forest (200 trees)** | 1.000     | **1.000** |

The Random Forest slightly outperformed the single tree on the held-out test set and produced a perfect confusion matrix (no false positives/negatives on this split).

### 4. Interpret feature importances
Top predictors from the Random Forest:

| Feature   | Importance |
|-----------|-----------|
| `cp` (chest pain type)      | 0.145 |
| `thalach` (max heart rate)  | 0.118 |
| `ca` (major vessels colored)| 0.111 |
| `oldpeak` (ST depression)   | 0.106 |
| `thal` (thalassemia)        | 0.102 |
| `age`                       | 0.092 |
| `chol` (cholesterol)        | 0.077 |

`fbs` (fasting blood sugar) and `restecg` contributed the least to predictions.

### 5. Evaluate using cross-validation
5-fold cross-validation was used to confirm the results weren't a fluke of one train/test split:

| Model                     | CV Scores                     | Mean Accuracy |
|----------------------------|-------------------------------|---------------|
| Decision Tree (depth = 9)  | [1.0, 1.0, 1.0, 0.99, 1.0]     | 0.998         |
| Random Forest (200 trees) | [1.0, 1.0, 1.0, 1.0, 0.985]    | 0.997         |

## 📊 Visualizations
- Decision tree structure (matplotlib + Graphviz)
- Train vs. test accuracy curve across tree depths (overfitting analysis)
- Confusion matrix (Random Forest)
- Feature importance bar chart

## ⚠️ Note on Results
Accuracy on this dataset is unusually high (near-perfect). This version of `heart.csv` is a widely-used but known-to-contain-duplicates variant of the original UCI Cleveland heart disease dataset, so results here should be read as a demonstration of the modeling workflow rather than a benchmark of real-world diagnostic accuracy. Flagging this is intentional — it reflects good data-hygiene practice.

## 🚀 How to Run
```bash
pip install scikit-learn graphviz matplotlib pandas
python heart_tree_models.py
```
> Requires the Graphviz system binary (`dot`) installed separately from the Python `graphviz` package for tree visualization to work.

## 📁 Repo Structure
```
├── heart.csv
├── heart_tree_models.py
└── README.md
```

## 🔑 Key Takeaways
- Unconstrained decision trees overfit almost immediately (train acc = 1.0), reinforcing why depth control / pruning matters.
- Random Forests reduce variance by averaging many trees, giving more stable and often better generalization than a single tree.
- Chest pain type, max heart rate, and number of major vessels are the strongest clinical predictors of heart disease in this dataset.
- Cross-validation is essential to confirm a single train/test split wasn't just a lucky (or unlucky) draw.
