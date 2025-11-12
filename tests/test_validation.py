import pandas as pd
import pytest
from ml_framework.data.validation import DataValidator


def test_schema_validation():
    df = pd.DataFrame({'col1': [1, 2], 'col2': ['a', 'b']})
    
    # Should pass
    assert DataValidator.validate_schema(df, ['col1', 'col2'])
    
    # Should fail
    with pytest.raises(ValueError):
        DataValidator.validate_schema(df, ['col1', 'col_missing'])