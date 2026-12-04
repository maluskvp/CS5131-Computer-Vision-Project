"""Shared helpers for classical.py, deep.py, and generalization.py
Keeps splits, seeds and metrics identical across every model so that
the numbers are comparable.
"""
import random
import numpy as np
import pandas as pd

SEED = 42
META_COLS = ['Subject Focus', 'Eyes', 'Face', 'Near', 'Action', 'Accessory', 'Group', 'Collage', 'Human', 'Occlusion', 'Info', 'Blur']
SPLITS = {
    'random': ('splits/data/splits/random_train.csv', 'splits/data/splits/random_val.csv', 'splits/data/splits/random_test.csv'),
    'grouped': ('splits/data/splits/grouped_train.csv',
                'splits/data/splits/grouped_val.csv',
                'splits/data/splits/grouped_test.csv'),
}

def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed)

def load_split(name, part):
    """part in {'train', 'val', 'test'}. scores stay in Pawpularity points (1-100), not normalized to 0-1."""
    i = {'train': 0, 'val': 1, 'test': 2}[part]
    return pd.read_csv(SPLITS[name][i])

def metrics(y_true, y_pred):
    """RMSE and MAE in Pawpularity points, plus the residuals for plots"""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    resid = y_pred - y_true
    return {'rmse': float(np.sqrt(np.mean(resid ** 2))),
            'mae': float(np.mean(np.abs(resid))),
            'resid': resid}

def mean_baseline(train_df, eval_df):
    """Predict the train mean. its RMSE (about target std, ~20) is the baseline to beat"""
    return metrics(eval_df['Pawpularity'], np.full(len(eval_df), train_df['Pawpularity'].mean()))