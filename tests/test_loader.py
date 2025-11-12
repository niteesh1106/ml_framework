import pandas as pd
import pytest
from ml_framework.data.loader import CSVLoader


def test_csv_loader_loads_data():
    # Create sample data
    test_df = pd.DataFrame({'col1': [1, 2, 3], 'col2': ['a', 'b', 'c']})
    test_df.to_csv('test_data.csv', index=False)
    
    loader = CSVLoader('test_data.csv')
    df = loader.load()
    
    assert df.shape == (3, 2)
    assert list(df.columns) == ['col1', 'col2']