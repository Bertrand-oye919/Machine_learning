import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

def load_data(file_path):
    """Load data from a CSV file."""
    df = pd.read_csv(file_path)
    return df


# recall y = mx + b
def preprocess_data(df, test_size =0.3, random_state=42):
    """Preprocess the data: handle missing values, encode categorical variables, and scale numerical features."""

    # log transform the target variable 'price' to reduce skewness
    df['price'] = np.log1p(df['price'])

    # Separate features and target variable FIRST
    X = df.drop('price', axis=1)
    y = df['price']
    
    # NOW determine column types from X (not df)
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

    # fill values for categorical columns with mode
    for col in cat_cols:
        X[col].fillna(X[col].mode()[0], inplace=True)

    # fill values for numerical columns with median
    for col in num_cols:
        X[col].fillna(X[col].median(), inplace=True)
        
    # Preprocessing for numerical data
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Preprocessing for categorical data
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    # Combine preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_cols),
            ('cat', cat_transformer, cat_cols)
        ])
    
    # Create preprocessing and training pipeline
    model_pipeline = Pipeline(steps=[('preprocessor', preprocessor)])
    
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    # Fit and transform the training data, transform the test data
    X_train_processed = model_pipeline.fit_transform(X_train)
    X_test_processed = model_pipeline.transform(X_test)
    
    return X_train_processed, X_test_processed, y_train, y_test, model_pipeline