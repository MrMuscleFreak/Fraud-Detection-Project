"""
Train/test split setup - keep this consistent across notebooks!
"""
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.2

def get_train_test_split(df, target_col="Class"):
    """Split data with stratification so both sets have the same fraud ratio."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y  # Maintains class ratio in both sets
    )
    return X_train, X_test, y_train, y_test