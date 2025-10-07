# -*- coding: utf-8 -*-
"""
Created on Mon Sep 29 17:03:27 2025

@author: Kousha
"""


import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


SEED = 42
np.random.seed(SEED)

plt.style.use("seaborn-v0_8-darkgrid")
sns.set_context("talk")
sns.set_palette("magma")
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 150,
    "axes.titleweight": "bold",
    "axes.titlesize": 16,
    "axes.labelsize": 13,
    "legend.frameon": True,
    "legend.title_fontsize": 12,
    "savefig.bbox": "tight",
})

ART = Path("artifacts_kousha")
ART.mkdir(exist_ok=True)

def savefig_k(name_no_ext: str):
    p = ART / f"kousha_{name_no_ext}.png"
    plt.savefig(p)
    plt.close()
    print(f"Saved figure -> {p}")

# %% Step 1 — Data Processing
CSV = "Project 1 Data.csv"   

def normalize(col: str) -> str:
    return col.strip().lower().replace(" ", "_").replace("-", "_").replace(".", "_")


df_raw = pd.read_csv(CSV)
df_raw.columns = [normalize(c) for c in df_raw.columns]


num_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
if len(num_cols) < 3:
    raise ValueError("Expected at least 3 numeric feature columns for X, Y, Z.")

Xc, Yc, Zc = num_cols[:3]


candidates = [c for c in df_raw.columns if c not in [Xc, Yc, Zc]]
if not candidates:
    raise ValueError("Could not find a target column (step/label).")
step_col = candidates[0]


df = pd.DataFrame({
    "X": df_raw[Xc].astype(float),
    "Y": df_raw[Yc].astype(float),
    "Z": df_raw[Zc].astype(float),
    "step": df_raw[step_col].astype(int)
})


print("Shape:", df.shape)
print("Unique steps:", df["step"].nunique())
print(df.head())


clean_path = ART / "AER850_Project1_processed_kousha.csv"
df.to_csv(clean_path, index=False)
print(f"Saved clean data -> {clean_path}")

# %% Step 2 — Data Visualization
print("Class-wise descriptive stats (X, Y, Z):")
desc = df.groupby("step")[["X","Y","Z"]].describe()
desc_path = ART / "kousha_descriptive_stats_per_step.csv"
desc.to_csv(desc_path)
print(f"Saved descriptive stats -> {desc_path}")

# Histograms
for col in ["X", "Y", "Z"]:
    plt.figure()
    sns.histplot(df, x=col, hue="step", bins=30, element="step",
                 stat="density", common_norm=False, alpha=0.55)
    plt.title(f"Histogram of {col} by step — Kousha")
    plt.xlabel(col); plt.ylabel("Density")
    plt.legend(title="step", loc="upper right", ncol=2, fontsize=9)
    savefig_k(f"hist_{col}_by_step")

# Boxplots
for col in ["X", "Y", "Z"]:
    plt.figure()
    sns.boxplot(data=df, x="step", y=col, whis=1.5, fliersize=2)
    plt.title(f"Boxplot of {col} by step — Kousha")
    plt.xlabel("step"); plt.ylabel(col)
    savefig_k(f"box_{col}_by_step")

# Scatter matrix (pairwise)
pp = sns.pairplot(df, vars=["X","Y","Z"], hue="step",
                  plot_kws={'s':18, 'alpha':0.8, 'edgecolor':'none'},
                  diag_kind="hist", corner=False)
pp.fig.suptitle("Scatter Matrix (X, Y, Z) — Kousha", y=1.02, fontsize=16, fontweight="bold")
pp.savefig(ART / "kousha_scatter_matrix.png")
plt.close('all')
print(f"Saved figure -> {ART / 'kousha_scatter_matrix.png'}")

print("Step 2 complete — figures saved.")

# %% Step 3 — Correlation Analysis
corr = df[["X","Y","Z"]].corr(method="pearson")
print("Pearson correlation (rounded):")
print(corr.round(3))

plt.figure()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
            cbar_kws={"shrink": .8, "label": "Correlation"})
plt.title("Pearson Correlation (X, Y, Z) — Kousha")
savefig_k("pearson_heatmap")

# Class centroids
centroids = df.groupby("step")[["X","Y","Z"]].mean().round(4)
cent_path = ART / "kousha_class_centroids.csv"
centroids.to_csv(cent_path)
print(f"Saved centroids -> {cent_path}")

print("Step 3 complete.")

# %% Step 4 — Classification Model Development
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

# Split data (seeded + stratified)
X_vals = df[["X","Y","Z"]].values
y_vals = df["step"].values
X_train, X_test, y_train, y_test = train_test_split(
    X_vals, y_vals, test_size=0.2, random_state=SEED, stratify=y_vals
)
print("Train/Test split: stratified 80/20.")

# Define pipelines
pipelines = {
    "log_reg": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]),
    "svm_rbf": Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel='rbf', probability=True, random_state=SEED))]),
    "knn": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
    "rf": Pipeline([("clf", RandomForestClassifier(random_state=SEED))])
}

# Parameter grids
param_grids = {
    "log_reg": {"clf__C": [0.1, 1, 10]},
    "svm_rbf": {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.1, 0.01]},
    "knn": {"clf__n_neighbors": [3,5,7,9]},
}

results = {}

# GridSearchCV for 3 models
for name in ["log_reg","svm_rbf","knn"]:
    print(f"\nTuning {name} (GridSearchCV)...")
    gs = GridSearchCV(pipelines[name], param_grid=param_grids[name],
                      scoring="f1_macro", cv=5, n_jobs=-1)
    gs.fit(X_train, y_train)
    y_pred = gs.best_estimator_.predict(X_test)
    print(f"Best params for {name}: {gs.best_params_}")
    rep = classification_report(y_test, y_pred, digits=3)
    print(rep)
    results[name] = {"estimator": gs.best_estimator_, "f1": f1_score(y_test, y_pred, average='macro')}
    # persist report
    (ART / f"kousha_report_{name}.txt").write_text(
        f"Best params: {gs.best_params_}\n\n{rep}", encoding="utf-8"
    )

# RandomizedSearchCV for Random Forest
print("\nTuning rf (RandomizedSearchCV)...")
rs = RandomizedSearchCV(
    pipelines["rf"],
    param_distributions={
        "clf__n_estimators": [100,200,300,400],
        "clf__max_depth": [None,10,20,30],
        "clf__min_samples_split": [2,5,10],
        "clf__min_samples_leaf": [1,2,4]
    },
    n_iter=12, scoring="f1_macro", cv=5, random_state=SEED, n_jobs=-1
)
rs.fit(X_train, y_train)
y_pred = rs.best_estimator_.predict(X_test)
print(f"Best params for rf: {rs.best_params_}")
rep = classification_report(y_test, y_pred, digits=3)
print(rep)
results["rf"] = {"estimator": rs.best_estimator_, "f1": f1_score(y_test, y_pred, average='macro')}
(ART / "kousha_report_rf.txt").write_text(
    f"Best params: {rs.best_params_}\n\n{rep}", encoding="utf-8"
)

# Best model summary
best_name = max(results, key=lambda k: results[k]["f1"])
best_f1 = results[best_name]["f1"]
print(f"\nBest single model by F1-macro: {best_name} = {best_f1:.3f}")

# %% Step 5 — Model Performance and Confusion Matrix
from sklearn.metrics import confusion_matrix

best_model = results["log_reg"]["estimator"]  
y_pred_best = best_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred_best)
plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="magma",
            cbar_kws={"shrink": .8, "label": "Count"})
plt.title("Confusion Matrix — Logistic Regression (Kousha)")
plt.xlabel("Predicted step"); plt.ylabel("True step")
savefig_k("confusion_log_reg")

print("Step 5 complete — confusion matrix saved.")

# %% Step 6 — Stacking Classifier
from sklearn.ensemble import StackingClassifier

base_models = [
    ("svm", results["svm_rbf"]["estimator"]),
    ("rf", results["rf"]["estimator"])
]

stack = StackingClassifier(
    estimators=base_models,
    final_estimator=LogisticRegression(max_iter=2000, random_state=SEED),
    passthrough=True
)

print("Fitting stacking classifier...")
stack.fit(X_train, y_train)
y_pred_stack = stack.predict(X_test)

rep_stack = classification_report(y_test, y_pred_stack, digits=3)
print(rep_stack)
(ART / "kousha_report_stacking.txt").write_text(rep_stack, encoding="utf-8")

cm_stack = confusion_matrix(y_test, y_pred_stack)
plt.figure()
sns.heatmap(cm_stack, annot=True, fmt="d", cmap="viridis",
            cbar_kws={"shrink": .8, "label": "Count"})
plt.title("Confusion Matrix — Stacking (SVM + RF → LR) — Kousha")
plt.xlabel("Predicted step"); plt.ylabel("True step")
savefig_k("confusion_stacking")

print("Step 6 complete — stacking confusion matrix saved.")

# %% Step 7 — Final Model and Predictions
from joblib import dump

final_model = results["log_reg"]["estimator"]  # LR was your chosen final
final_path = ART / "kousha_final_model.joblib"
dump(final_model, final_path)
print(f"Saved final model -> {final_path}")

coords = np.array([
    [9.375, 3.0625, 1.51],
    [6.995, 5.125, 0.3875],
    [0, 3.0625, 1.93],
    [9.4, 3, 1.8],
    [9.4, 3, 1.3]
])

pred_steps = final_model.predict(coords)
pred_df = pd.DataFrame(coords, columns=["X","Y","Z"]).assign(predicted_step=pred_steps.astype(int))
pred_path = ART / "kousha_given_coords_predictions.csv"
pred_df.to_csv(pred_path, index=False)
print(f"Saved predictions -> {pred_path}")
print(pred_df)

print("Step 7 complete — model saved and predictions generated.")


