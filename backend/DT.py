from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

def transform_data(df):
    print("\nPerforming Transformation...")

    # Encode employment_type
    if 'employment_type' in df.columns:
        le = LabelEncoder()
        df['employment_type'] = le.fit_transform(df['employment_type'].astype(str))

    # Combine text columns
    df['text'] = df['description'] + " " + df['requirements'].astype(str)

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    X_text = vectorizer.fit_transform(df['text'])

    # Scaling
    scaler = StandardScaler(with_mean=False)
    X_scaled = scaler.fit_transform(X_text)

    print("Transformation complete. TF-IDF shape:", X_scaled.shape)
    return df, X_scaled
