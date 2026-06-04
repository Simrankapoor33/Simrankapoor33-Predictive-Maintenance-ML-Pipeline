"""
Feature Engineering for Predictive Maintenance
Derives meaningful statistical and domain features from raw sensor data.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """
    Transforms raw sensor data into rich ML-ready features.

    Feature categories:
    1. Rolling statistics  — capture trends over time windows
    2. Lag features        — capture temporal dependencies
    3. Domain-derived      — physics/engineering knowledge
    4. Cross-sensor ratios — capture inter-sensor anomalies
    """

    def __init__(self, window_sizes=[5, 10, 20]):
        self.window_sizes = window_sizes
        self.scaler = StandardScaler()
        self.le = LabelEncoder()
        self.feature_names_ = []

    def fit_transform(self, df):
        return self._build_features(df, fit=True)

    def transform(self, df):
        return self._build_features(df, fit=False)

    def _build_features(self, df, fit=True):
        df = df.copy().sort_values(['machine_id', 'timestamp']).reset_index(drop=True)

        sensor_cols = ['temperature', 'vibration', 'pressure', 'current', 'rpm', 'oil_level', 'humidity']

        # ── 1. Rolling Statistics ─────────────────────────────────────────────
        for col in sensor_cols:
            for w in self.window_sizes:
                grouped = df.groupby('machine_id')[col]
                df[f'{col}_roll_mean_{w}'] = grouped.transform(
                    lambda x: x.rolling(w, min_periods=1).mean()
                )
                df[f'{col}_roll_std_{w}'] = grouped.transform(
                    lambda x: x.rolling(w, min_periods=1).std().fillna(0)
                )
                df[f'{col}_roll_max_{w}'] = grouped.transform(
                    lambda x: x.rolling(w, min_periods=1).max()
                )

        # ── 2. Lag Features ───────────────────────────────────────────────────
        for col in sensor_cols:
            for lag in [1, 3, 6]:
                df[f'{col}_lag_{lag}'] = df.groupby('machine_id')[col].shift(lag).fillna(
                    df[col]
                )

        # ── 3. Rate of Change (delta) ─────────────────────────────────────────
        for col in sensor_cols:
            df[f'{col}_delta'] = df.groupby('machine_id')[col].diff().fillna(0)
            df[f'{col}_delta_abs'] = df[f'{col}_delta'].abs()

        # ── 4. Domain-Derived Features ────────────────────────────────────────
        # Thermal stress index: high temp + high current = stress
        df['thermal_stress'] = (df['temperature'] / 100) * (df['current'] / 15)

        # Mechanical wear index: vibration amplitude relative to baseline
        df['mech_wear_index'] = df['vibration'] * df['vibration_roll_std_10'] + 1e-6

        # Power factor proxy: current × rpm normalised
        df['power_proxy'] = (df['current'] * df['rpm']) / (15 * 1500)

        # Lubrication health: oil level × pressure
        df['lube_health'] = (df['oil_level'] / 100) * df['pressure']

        # Anomaly score: z-score of temperature rolling mean deviation
        df['temp_zscore'] = (
            (df['temperature'] - df['temperature_roll_mean_20']) /
            (df['temperature_roll_std_20'] + 1e-6)
        )

        # Vibration spike ratio
        df['vib_spike_ratio'] = df['vibration'] / (df['vibration_roll_mean_20'] + 1e-6)

        # ── 5. Time-Based Features ────────────────────────────────────────────
        df['hour']       = pd.to_datetime(df['timestamp']).dt.hour
        df['day_of_week']= pd.to_datetime(df['timestamp']).dt.dayofweek
        df['is_weekend']  = (df['day_of_week'] >= 5).astype(int)
        df['shift']       = pd.cut(
            df['hour'],
            bins=[-1, 8, 16, 24],
            labels=[0, 1, 2]
        ).astype(int)

        # ── 6. Machine Encoding ───────────────────────────────────────────────
        if fit:
            df['machine_enc'] = self.le.fit_transform(df['machine_id'])
        else:
            df['machine_enc'] = self.le.transform(df['machine_id'])

        # ── 7. Drop raw identifiers, keep numeric features ────────────────────
        feature_df = df.drop(columns=['timestamp', 'machine_id'], errors='ignore')

        # Separate target
        if 'failure' in feature_df.columns:
            y = feature_df.pop('failure')
        else:
            y = None

        # Fill any remaining NaNs
        feature_df = feature_df.fillna(feature_df.median())

        self.feature_names_ = feature_df.columns.tolist()

        # ── 8. Scale features ─────────────────────────────────────────────────
        if fit:
            X_scaled = self.scaler.fit_transform(feature_df)
        else:
            X_scaled = self.scaler.transform(feature_df)

        X_df = pd.DataFrame(X_scaled, columns=self.feature_names_)

        return (X_df, y) if y is not None else X_df


def get_feature_importance_groups():
    """Returns human-readable feature group descriptions."""
    return {
        "Raw Sensors":       ["temperature", "vibration", "pressure", "current", "rpm", "oil_level", "humidity"],
        "Rolling Stats":     ["_roll_mean_", "_roll_std_", "_roll_max_"],
        "Lag Features":      ["_lag_"],
        "Rate of Change":    ["_delta"],
        "Domain Features":   ["thermal_stress", "mech_wear_index", "power_proxy", "lube_health", "temp_zscore", "vib_spike_ratio"],
        "Temporal":          ["hour", "day_of_week", "is_weekend", "shift"],
    }