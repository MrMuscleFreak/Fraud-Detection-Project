"""
Dumb baselines for comparison - spoiler: they all suck at catching fraud.
"""
import numpy as np

class MajorityClassBaseline:
    """Just says 'not fraud' for everything. 99.83% accuracy, 0% useful."""
    def __init__(self):
        self.majority_class = None
    
    def fit(self, X, y):
        # figure out which class appears most
        self.majority_class = y.value_counts().idxmax()
        return self
    
    def predict(self, X):
        # just return majority class for everything
        return np.full(len(X), self.majority_class)
    
    def predict_proba(self, X):
        n_samples = len(X)
        if self.majority_class == 0:
            return np.column_stack([np.ones(n_samples), np.zeros(n_samples)])
        else:
            return np.column_stack([np.zeros(n_samples), np.ones(n_samples)])


class RandomGuessBaseline:
    """Random coin flip weighted by class distribution. Still bad."""
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.fraud_ratio = None
    
    def fit(self, X, y):
        # just need the fraud rate
        self.fraud_ratio = y.mean()
        return self
    
    def predict(self, X):
        # random guess weighted by class distribution
        np.random.seed(self.random_state)
        return np.random.choice([0, 1], size=len(X), p=[1 - self.fraud_ratio, self.fraud_ratio])
    
    def predict_proba(self, X):
        n_samples = len(X)
        return np.column_stack([
            np.full(n_samples, 1 - self.fraud_ratio),
            np.full(n_samples, self.fraud_ratio)
        ])


class AmountThresholdBaseline:
    """Flags high-value transactions as fraud. Simple but catches something at least."""
    def __init__(self, threshold=None, percentile=95):
        self.threshold = threshold
        self.percentile = percentile
    
    def fit(self, X, y):
        # set threshold from percentile if not provided
        if self.threshold is None:
            self.threshold = np.percentile(X['Amount'], self.percentile)
        return self
    
    def predict(self, X):
        # anything above threshold = fraud
        return (X['Amount'] > self.threshold).astype(int).values
    
    def predict_proba(self, X):
        # fake probabilities based on distance from threshold
        amounts = X['Amount'].values
        proba_fraud = np.clip(amounts / (self.threshold * 2), 0, 1)
        return np.column_stack([1 - proba_fraud, proba_fraud])