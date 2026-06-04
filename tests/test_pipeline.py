"""
Unit tests for the Predictive Maintenance Pipeline.
"""
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.generate_data import generate_sensor_data
from utils.feature_engineering import FeatureEngineer


def test_data_generation():
    df = generate_sensor_data(n_samples=100)
    assert len(df) == 100
    assert 'failure' in df.columns
    assert df['failure'].isin([0, 1]).all()

def test_feature_engineering():
    df = generate_sensor_data(n_samples=200)
    fe = FeatureEngineer(window_sizes=[5])
    X, y = fe.fit_transform(df)
    assert X.shape[0] == 200
    assert y.shape[0] == 200
    assert X.isnull().sum().sum() == 0
