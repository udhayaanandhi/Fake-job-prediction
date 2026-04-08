import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from DC import clean_data
from DI import integrate_data
from DT import transform_data
from DR import reduce_data
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

print("\n========== STEP 1: DATA PREPROCESSING ==========\n")

# Load dataset
data = pd.read_excel(r"C:\Users\udhaya\Desktop\dm\data.xlsx")
print("Original shape:", data.shape)

# ---- (i) Data Cleaning ----
cleaned_data = clean_data(data)
print("\nOutput after Cleaning:\n", cleaned_data.head())

# ---- (ii) Data Integration ----
integrated_data = integrate_data([cleaned_data])
print("\nOutput after Integration:\n", integrated_data.head())

# ---- (iii) Data Transformation ----
df, X_text = transform_data(integrated_data)

# ---- (iv) Data Reduction ----
df_reduced, X_reduced, X_non_negative = reduce_data(df, X_text)
print("\nOutput after Reduction:\n", df_reduced.head())

print("\n========== STEP 2: DATA MINING ==========\n")

# Prepare target
y = df_reduced['fraudulent']

# Split data for both PCA-based
X_train_r, X_test_r, y_train, y_test = train_test_split(X_reduced, y, test_size=0.2, random_state=42)
X_train_nn, X_test_nn, _, _ = train_test_split(X_non_negative, y, test_size=0.2, random_state=42)

# ---- Models ----
models = {
    "Naive Bayes": (MultinomialNB(), X_train_nn, X_test_nn),
    "Logistic Regression": (LogisticRegression(max_iter=1000, solver='saga'), X_train_r, X_test_r),
    "SVM": (LinearSVC(max_iter=5000), X_train_r, X_test_r),
    "Decision Tree": (DecisionTreeClassifier(max_depth=10, random_state=42), X_train_r, X_test_r),
    "KNN": (KNeighborsClassifier(n_neighbors=5), X_train_r, X_test_r)
}

accuracy_scores = {}
conf_matrices = {}  # ✅ FIX ADDED

# ---- Training and Evaluation ----
for name, (model, Xtr, Xte) in models.items():
    print(f"\n----- Running {name} Classifier -----")
    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    acc = accuracy_score(y_test, y_pred)
    accuracy_scores[name] = acc
    conf_matrices[name] = confusion_matrix(y_test, y_pred)   # ✅ save confusion matrix

    print(classification_report(y_test, y_pred))
    print(f"{name} Accuracy: {acc:.4f}")

print("\n========== STEP 3: PATTERN EVALUATION ==========\n")

# ---- Confusion Matrix  ----
for name, (model, _, Xte) in models.items():
    y_pred = model.predict(Xte)
    cm = conf_matrices[name]
    print(f"\nConfusion Matrix for {name}:\n", cm)
    if hasattr(model, "predict_proba"):
        auc = roc_auc_score(y_test, model.predict_proba(Xte)[:, 1])
        print(f"ROC-AUC for {name}: {auc:.4f}")

print("\n========== STEP 4: VISUALIZATION ==========\n")


# ---- Accuracy Comparison Bar Chart ----
plt.figure(figsize=(10, 6))

models_list = list(accuracy_scores.keys())
accuracy_list = list(accuracy_scores.values())

bars = plt.bar(models_list, accuracy_list,
               color=['#dce6f2', '#bdd7ee', '#9cc3e5', '#6fa8dc', '#3d85c6'])

# Add accuracy labels
for bar, acc in zip(bars, accuracy_list):
    plt.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.002,
             f"{acc:.4f}",
             ha='center', va='bottom',
             fontsize=10, fontweight='bold')

plt.title("Model Accuracy Comparison", fontsize=14)
plt.ylabel("Accuracy")
plt.ylim(0.90, 1.00)
plt.grid(axis='y', linestyle='--', alpha=0.3)
plt.show()

# ✅ 2. Correlation Heatmap
plt.figure(figsize=(10, 6))
numeric_df = df_reduced.select_dtypes(include=['int64', 'float64'])
sns.heatmap(numeric_df.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ✅ 3. ALL CONFUSION MATRICES IN ONE FIGURE
plt.figure(figsize=(15, 10))
i = 1
for name in models.keys():
    plt.subplot(2, 3, i)
    sns.heatmap(conf_matrices[name], annot=True, fmt="d", cmap="Blues")
    plt.title(f"{name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    i += 1
plt.tight_layout()
plt.show()

# ✅ 4. Pie Chart – Real vs Fake Jobs
plt.figure(figsize=(6, 6))
df_reduced["fraudulent"].value_counts().plot.pie(
    labels=["Real Jobs", "Fake Jobs"],
    autopct="%1.2f%%",
    explode=[0, 0.1],
    shadow=True,
    startangle=90
)
plt.title("Fake vs Real Job Posting Distribution")
plt.ylabel("")
plt.show()

# ✅ 5. Decision Tree – Feature Importance
dt = models["Decision Tree"][0]
importance = dt.feature_importances_

plt.figure(figsize=(8, 5))
plt.bar(range(20), importance[:20])
plt.title("Decision Tree – Top 20 Feature Importance")
plt.xlabel("Feature Index")
plt.ylabel("Importance")
plt.show()

# ✅ 6. Logistic Regression – Coefficients
lr = models["Logistic Regression"][0]
coef = lr.coef_[0]

plt.figure(figsize=(8, 5))
plt.bar(range(20), coef[:20])
plt.title("Logistic Regression – Top 20 Coefficients")
plt.xlabel("Feature Index")
plt.ylabel("Coefficient Value")
plt.show()

print("\n✅ Visualization Completed Successfully!")
print("\nAll steps executed successfully ✅")
