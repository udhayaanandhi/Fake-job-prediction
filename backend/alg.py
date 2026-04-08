# alg.py
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

def run_algorithms(X_train, X_test, y_train, y_test):
    print("\n========== STEP 2: DATA MINING ==========\n")
    models = {}

    # 1. Naive Bayes
    nb = MultinomialNB(alpha=1.0)
    nb.fit(X_train, y_train)
    y_pred = nb.predict(X_test)
    print("\n--- Naive Bayes ---")
    print(classification_report(y_test, y_pred))
    models["Naive Bayes"] = (nb, y_pred, accuracy_score(y_test, y_pred))

    # 2. Logistic Regression
    lr = LogisticRegression(max_iter=1000, C=1.0, solver='saga')
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    print("\n--- Logistic Regression ---")
    print(classification_report(y_test, y_pred))
    models["Logistic Regression"] = (lr, y_pred, accuracy_score(y_test, y_pred))

    # 3. SVM
    svc = LinearSVC(C=1.0, max_iter=5000)
    svc.fit(X_train, y_train)
    y_pred = svc.predict(X_test)
    print("\n--- Linear SVM ---")
    print(classification_report(y_test, y_pred))
    models["SVM"] = (svc, y_pred, accuracy_score(y_test, y_pred))

    # 4. Decision Tree (after dimensionality reduction)
    svd = TruncatedSVD(n_components=200, random_state=42)
    X_train_r = svd.fit_transform(X_train)
    X_test_r = svd.transform(X_test)
    dt = DecisionTreeClassifier(max_depth=10, random_state=42)
    dt.fit(X_train_r, y_train)
    y_pred = dt.predict(X_test_r)
    print("\n--- Decision Tree ---")
    print(classification_report(y_test, y_pred))
    models["Decision Tree"] = (dt, y_pred, accuracy_score(y_test, y_pred))

    # 5. KNN (with scaling)
    svd = TruncatedSVD(n_components=100, random_state=42)
    X_train_r = svd.fit_transform(X_train)
    X_test_r = svd.transform(X_test)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_r)
    X_test_s = scaler.transform(X_test_r)
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_s, y_train)
    y_pred = knn.predict(X_test_s)
    print("\n--- K-Nearest Neighbors ---")
    print(classification_report(y_test, y_pred))
    models["KNN"] = (knn, y_pred, accuracy_score(y_test, y_pred))

    print("\n✅ All algorithms executed successfully.")
    return models
