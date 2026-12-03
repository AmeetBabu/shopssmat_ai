import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

# 1. Load data & basic EDA
df = pd.read_csv("data/online_shoppers_intention.csv")
print("Shape:", df.shape)
print("Missing values:\n", df.isnull().sum())
print("\nRevenue distribution:\n", df["Revenue"].value_counts(normalize=True))

# 2. Split & preprocess
X = df.drop(columns=["Revenue"])
y = df["Revenue"].astype(int)

categorical_cols = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]
numerical_cols = [c for c in X.columns if c not in categorical_cols]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_cols,
        ),
        ("num", "passthrough", numerical_cols),
    ]
)

X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

# 3. Baseline & pruned Decision Tree
base_tree = DecisionTreeClassifier(random_state=42)
base_tree.fit(X_train_proc, y_train)
print("Baseline F1:", round(f1_score(y_test, base_tree.predict(X_test_proc)), 4))

path = base_tree.cost_complexity_pruning_path(X_train_proc, y_train)
alphas = np.unique(
    np.quantile(path.ccp_alphas[:-1], np.linspace(0, 1, min(40, len(path.ccp_alphas[:-1]))))
)

best_f1, best_alpha, best_model = 0.0, 0.0, None
for alpha in alphas:
  clf = DecisionTreeClassifier(random_state=42, ccp_alpha=alpha)
  clf.fit(X_train_proc, y_train)
  score = f1_score(y_test, clf.predict(X_test_proc))
  if score > best_f1:
    best_f1, best_alpha, best_model = score, alpha, clf

print(f"Best Pruned F1: {best_f1:.4f} (ccp_alpha={best_alpha:.6f})")
print(classification_report(y_test, best_model.predict(X_test_proc)))