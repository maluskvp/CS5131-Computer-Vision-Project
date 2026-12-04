# to run: python classical.py --split grouped (validation only)
#         python classical.py --split grouped --final (touch test set once, at the end)
import argparse, os
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from common import *

IMG_DIR = 'train/'

def extract_features(ids):
    """one feature vector per image id.
    HSV color histogram (e.g. 8x8x8 bins)
    HOG on a 128x128 grayscale resize (skimage.feature.hog)
    mean/std of brightness for a blur/contrast cue.
    """
    features = []
    for img_id in ids:
        img = Image.open(f"{IMG_DIR}{img_id}.jpg").convert('RGB').resize((128, 128))

        # color: 8x8x8 HSV histogram, normalized to sum to 1
        hsv = np.array(img.convert('HSV'))
        hsv_hist, _ = np.histogramdd(hsv.reshape(-1, 3), bins=(8, 8, 8), range=((0, 256),) * 3)
        hsv_hist = (hsv_hist / hsv_hist.sum()).ravel()

        # shape/texture: HOG on grayscale
        gray = np.array(img.convert('L'), dtype=float)
        hog_features = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))

        # brightness/contrast cues: mean and std of grayscale
        etc_features = np.array([gray.mean(), gray.std()])
        features.append(np.concatenate([hsv_hist, hog_features, etc_features]))
    return np.array(features, dtype=np.float32)



def get_features(df, cache):
    # load from cache if available
    if os.path.exists(cache):
        return np.load(cache)
    # extract features and save to cache
    X = extract_features(df['Id'])
    np.save(cache, X)
    return X

def build_models():
    """ return {name: sklearn Pipeline}. start with Ridge, SVR(rbf), RandomForestRegressor.
    Use StandardScaler inside a Pipeline so scaling is fit on train only.
    """
    return {
        'ridge': Pipeline([('scale', StandardScaler()), ('m', Ridge(alpha=1e5))]),
        'svr': Pipeline([('scale', StandardScaler()), ('m', SVR(kernel='rbf', C=10.0, epsilon=2.0))]),
        'rf': Pipeline([('m', RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=SEED))]),
    }
    
def make_sets(split, part, df, X):
    """feature matrices for one part: image/meta/image+meta"""
    M = df[META_COLS].values
    return {'image': X, 'meta': M, 'image+meta': np.hstack([X, M])}

def main():
    # parse args, load train/val, extract features, run each model on each feature set, print results
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=SPLITS, default='grouped')
    ap.add_argument('--final', action='store_true')
    args = ap.parse_args()
    set_seed()

    train, val = load_split(args.split, 'train'), load_split(args.split, 'val')
    y_train, y_val = train['Pawpularity'].values, val['Pawpularity'].values
    X_train = get_features(train, f'features_{args.split}_train.npy')   # one cache per part
    X_val = get_features(val, f'features_{args.split}_val.npy')
    train_sets = make_sets(args.split, 'train', train, X_train)
    val_sets = make_sets(args.split, 'val', val, X_val)

    base = mean_baseline(train, val)
    print(f"split={args.split}  predict-the-mean val: rmse={base['rmse']:.2f} mae={base['mae']:.2f}")

    rows, val_preds = [], {}
    for feature_name in train_sets:
        for model_name in build_models():
            model = build_models()[model_name] # unfitted model
            model.fit(train_sets[feature_name], y_train)
            pred = model.predict(val_sets[feature_name])
            m = metrics(y_val, pred)
            rows.append((feature_name, model_name, m['rmse'], m['mae']))
            val_preds[(feature_name, model_name)] = pred

    results = pd.DataFrame(rows, columns=['features', 'model', 'rmse', 'mae'])
    results.loc[len(results)] = ['mean', '-', base['rmse'], base['mae']]
    print(results.to_string(index=False, float_format=lambda v: f'{v:.2f}'))
    results.to_csv(f'classical_results_{args.split}.csv', index=False)

    # best config by validation rmse (never by test, to avoid overfitting)
    best = results[results['model'] != '-'].sort_values('rmse').iloc[0]
    best_key = (best['features'], best['model'])
    print(f"best on val: {best_key}  rmse={best['rmse']:.2f}")
    pd.DataFrame({'Id': val['Id'], 'y_true': y_val, 'y_pred': val_preds[best_key]}).to_csv(f'classical_val_predictions_{args.split}.csv', index=False)

    if args.final:
        # the one test eval: refit the best config on train, score on the test
        test = load_split(args.split, 'test')
        X_test = get_features(test, f'features_{args.split}_test.npy')
        test_sets = make_sets(args.split, 'test', test, X_test)
        model = build_models()[best_key[1]]
        model.fit(train_sets[best_key[0]], y_train)
        
        pred = model.predict(test_sets[best_key[0]])
        m = metrics(test['Pawpularity'].values, pred)

        print(f"Test {best_key}: rmse={m['rmse']:.2f} mae={m['mae']:.2f}")
        pd.DataFrame({'Id': test['Id'], 'y_true': test['Pawpularity'].values, 'y_pred': pred}).to_csv(f'classical_test_predictions_{args.split}.csv', index=False)

if __name__ == '__main__':
    main()