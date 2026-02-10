import pandas as pd
import os

def load_data(filename="creditcard.csv"):
    
    # Construct path to data folder
    file_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", filename)
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    
    df = pd.read_csv(file_path)
    return df
