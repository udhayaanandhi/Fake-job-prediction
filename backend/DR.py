import pandas as pd
import numpy as np
from sklearn.decomposition import PCA

def reduce_data(df, X_text, n_components=100, corr_threshold=0.9):
    print("\nPerforming Data Reduction...")

    # Drop columns with too many missing values
    high_na_cols = ['salary_range', 'benefits']
    df = df.drop(columns=[col for col in high_na_cols if col in df.columns], errors='ignore')

    # Remove highly correlated numeric features
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    corr_matrix = df[numeric_cols].corr().abs()

    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > corr_threshold)]
    df = df.drop(columns=to_drop, errors='ignore')

    X_non_negative = X_text        # For Naive Bayes
    X_reduced = PCA(n_components=n_components).fit_transform(X_text.toarray())  # For other models

    print("Data reduced successfully!")
    print("Reduced TF-IDF shape:", X_reduced.shape)
    print("Remaining numeric features shape:", df[numeric_cols].shape)

    return df, X_reduced, X_non_negative
