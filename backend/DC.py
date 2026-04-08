import re
import pandas as pd
def clean_data(df):
    print("Missing values before cleaning:\n", df.isnull().sum())
    
    # Drop unnecessary columns
    df = df.drop(columns=['salary_range', 'telecommuting','education'], errors='ignore')
    
    # Fill or drop missing values
    df = df.fillna('Unknown')
    
    # Remove duplicates
    df = df.drop_duplicates(subset=['job_id'])
    
    df['description'] = df['description'].str.replace('[^a-zA-Z ]', '')
    text_cols = ['description', 'requirements']
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].astype(str)
            # Remove HTML tags
            df[col] = df[col].apply(lambda x: re.sub(r'<.*?>', ' ', x))
            # Remove special symbols & numbers
            df[col] = df[col].apply(lambda x: re.sub(r'[^a-zA-Z ]', ' ', x))
            # Convert to lowercase
            df[col] = df[col].str.lower().str.strip()
    
    # --- 5. Encode binary columns ---
    for col in ['has_company_logo', 'has_questions']:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: 1 if str(x).lower() in ['true', '1', 'yes'] else 0)
    
    print(" Data cleaned successfully!")
    print("Shape after cleaning:", df.shape)
    return df

