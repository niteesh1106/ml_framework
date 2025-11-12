import pandas as pd
from ml_framework.data.processor import IdentifierDropper, LabelLeakageDropper


def test_identifier_dropper():
    df = pd.DataFrame({'id': [1, 2], 'feature': [10, 20]})
    dropper = IdentifierDropper()
    result = dropper.fit_transform(df)
    
    assert 'id' not in result.columns
    assert 'feature' in result.columns


def test_label_leakage_dropper():
    df = pd.DataFrame({'MRR': [100, 200], 'feature': [10, 20]})
    dropper = LabelLeakageDropper()
    result = dropper.fit_transform(df)
    
    assert 'MRR' not in result.columns
    assert 'feature' in result.columns
