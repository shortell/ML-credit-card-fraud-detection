from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE


def get_data():
    return pd.read_csv('creditcard.csv')


def create_features(df):
    return df[['Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
               'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
               'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'Amount',]]


def create_target(df):
    return df['Class']


def encode_time_cyclical(X, time_column='Time'):
    """
    Encodes time into sine and cosine components.
    """
    X_copy = X.copy()
    seconds_in_day = 24 * 60 * 60  # 86400

    # Get the time within a 24-hour window
    day_seconds = X_copy[time_column] % seconds_in_day

    X_copy['time_sin'] = np.sin(2 * np.pi * day_seconds / seconds_in_day)
    X_copy['time_cos'] = np.cos(2 * np.pi * day_seconds / seconds_in_day)

    # Drop original to prevent redundancy
    return X_copy.drop(columns=[time_column])


def split_data(X, y, test_size=0.2, val_size=0.2, random_state=35):
    """
    Splits data into Training, Validation, and Test sets.
    """
    # 1. First split: Separate out the Test set
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )

    # 2. Second split: Separate Training into Train and Val
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=val_size,
        stratify=y_train,
        random_state=random_state
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def apply_smote(X_train, y_train, target_ratio=1/99, random_state=35):
    """
    Applies SMOTE to the training set to reach a specific minority ratio.
    Default ratio is ~1% (1 minority for every 99 majority).
    """
    sm = SMOTE(sampling_strategy=target_ratio, random_state=random_state)
    X_resampled, y_resampled = sm.fit_resample(X_train, y_train)
    return X_resampled, y_resampled


def scale_amount(X_train, X_val, X_test, column='Amount'):
    """
    Scales the Amount column using Z-score normalization.
    Fit on Train, transform Val and Test to avoid leakage.
    """
    scaler = StandardScaler()

    # We must reshape because the scaler expects a 2D array
    # fit_transform on training data
    X_train[column] = scaler.fit_transform(X_train[[column]])

    # transform validation and test data using the training mean/std
    X_val[column] = scaler.transform(X_val[[column]])
    X_test[column] = scaler.transform(X_test[[column]])

    return X_train, X_val, X_test
