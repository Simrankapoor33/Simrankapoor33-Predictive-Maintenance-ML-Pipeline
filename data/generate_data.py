"""
Synthetic Industrial Sensor Data Generator
Simulates real-world equipment sensor readings with failure patterns.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


def generate_sensor_data(n_samples=5000, seed=42):
    """
    Generate realistic sensor data with embedded failure patterns.

    Sensors simulated:
    - Temperature (°C): bearings, motor winding
    - Vibration (mm/s): rotational imbalance
    - Pressure (bar): hydraulic/pneumatic systems
    - Current (A): motor load
    - RPM: rotational speed
    - Oil Level (%): lubrication health
    - Humidity (%): environmental
    """
    np.random.seed(seed)

    timestamps = [datetime(2024, 1, 1) + timedelta(hours=i) for i in range(n_samples)]
    machine_ids = np.random.choice(['MACHINE_A', 'MACHINE_B', 'MACHINE_C', 'MACHINE_D'], n_samples)

    # Base normal readings
    temperature     = np.random.normal(65,  5,  n_samples)   # °C
    vibration       = np.random.normal(2.5, 0.5, n_samples)  # mm/s
    pressure        = np.random.normal(5.0, 0.3, n_samples)  # bar
    current         = np.random.normal(15,  2,  n_samples)   # A
    rpm             = np.random.normal(1500, 50, n_samples)   # RPM
    oil_level       = np.random.normal(75,  5,  n_samples)   # %
    humidity        = np.random.normal(45,  10, n_samples)   # %

    # Inject failure precursor patterns (last 20% of readings trend toward failure)
    failure_labels = np.zeros(n_samples, dtype=int)

    for i in range(n_samples):
        rand = np.random.random()

        # Simulate gradual degradation windows (~15% of data)
        if rand < 0.08:
            # Overheating failure pattern
            temperature[i]  += np.random.uniform(20, 45)
            vibration[i]    += np.random.uniform(1,  3)
            current[i]      += np.random.uniform(5,  10)
            failure_labels[i] = 1

        elif rand < 0.15:
            # Bearing wear / vibration failure
            vibration[i]    += np.random.uniform(3,  8)
            temperature[i]  += np.random.uniform(5,  15)
            rpm[i]          += np.random.uniform(-200, -50)
            failure_labels[i] = 1

        elif rand < 0.20:
            # Pressure drop / hydraulic failure
            pressure[i]     -= np.random.uniform(1.5, 3.0)
            current[i]      += np.random.uniform(3,   8)
            oil_level[i]    -= np.random.uniform(15,  30)
            failure_labels[i] = 1

    # Add realistic sensor noise
    temperature += np.random.normal(0, 0.5, n_samples)
    vibration   += np.random.normal(0, 0.1, n_samples)
    pressure    += np.random.normal(0, 0.05, n_samples)
    current     += np.random.normal(0, 0.3, n_samples)

    # Clip to physical bounds
    temperature = np.clip(temperature, 20, 150)
    vibration   = np.clip(vibration,   0,  20)
    pressure    = np.clip(pressure,    0,  15)
    current     = np.clip(current,     0,  50)
    rpm         = np.clip(rpm,         0,  3000)
    oil_level   = np.clip(oil_level,   0,  100)
    humidity    = np.clip(humidity,    0,  100)

    df = pd.DataFrame({
        'timestamp':   timestamps,
        'machine_id':  machine_ids,
        'temperature': np.round(temperature, 2),
        'vibration':   np.round(vibration,   3),
        'pressure':    np.round(pressure,    2),
        'current':     np.round(current,     2),
        'rpm':         np.round(rpm,         0),
        'oil_level':   np.round(oil_level,   1),
        'humidity':    np.round(humidity,    1),
        'failure':     failure_labels
    })

    return df


if __name__ == "__main__":
    df = generate_sensor_data()
    df.to_csv("sensor_data.csv", index=False)
    print(f"✅ Generated {len(df)} sensor readings")
    print(f"   Failure rate: {df['failure'].mean():.1%}")
    print(f"   Machines: {df['machine_id'].unique()}")
    print(df.head())