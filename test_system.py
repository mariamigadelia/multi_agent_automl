import pandas as pd
import numpy as np

# Create a sample dataset for testing
np.random.seed(42)

n_samples = 1000

data = {
    'age': np.random.randint(18, 80, n_samples),
    'income': np.random.randint(20000, 150000, n_samples),
    'education_years': np.random.randint(10, 22, n_samples),
    'credit_score': np.random.randint(300, 850, n_samples),
    'employment_length': np.random.randint(0, 40, n_samples),
    'num_dependents': np.random.randint(0, 5, n_samples),
    'city': np.random.choice(['NYC', 'LA', 'Chicago', 'Houston', None], n_samples),
    'approved': np.random.choice([0, 1], n_samples)
}

# Add some missing values
df = pd.DataFrame(data)
df.loc[np.random.choice(df.index, 50), 'income'] = np.nan
df.loc[np.random.choice(df.index, 30), 'credit_score'] = np.nan

# Save test dataset
df.to_csv('test_loan_data.csv', index=False)
print("Test dataset created: test_loan_data.csv")
print(f"Shape: {df.shape}")
print(f"\nColumns: {list(df.columns)}")
print(f"\nTarget: approved (Binary classification)")