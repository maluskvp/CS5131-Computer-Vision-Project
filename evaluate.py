"""evaluation + error analysis for any model that saves a predictions csv
input: a csv with columns Id, y_true, y_pred (scores in points 1-100),
       e.g. classical_val_predictions_grouped.csv
output: residual_hist_<tag>.png, worst_<tag>.png, summary
usage: python evaluate.py --pred classical_val_predictions_grouped.csv --tag classical_grouped

also works w/ deep models as long as predictions are saved in the same format and in points (not 0-1)"""
import argparse
import os

import matplotlib
matplotlib.use('Agg') # no display needed, write files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

def summarize(df):
    resid = df['y_pred'] - df['y_true']
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    mae = float(np.mean(np.abs(resid)))

    print(f'n={len(df)}  rmse={rmse:.2f}  mae={mae:.2f}')
    print(f'true  range: {df.y_true.min():.0f} to {df.y_true.max():.0f}  (std {df.y_true.std():.1f})')
    print(f'pred  range: {df.y_pred.min():.1f} to {df.y_pred.max():.1f}  (std {df.y_pred.std():.1f})')
    print(f'corr(true, pred) = {np.corrcoef(df.y_true, df.y_pred)[0, 1]:.3f}')

    # regression-to-the-mean check
    # mean prediction inside each true-score bin
    bins = pd.cut(df['y_true'], [0, 20, 40, 60, 80, 100])
    table = df.groupby(bins, observed=True).agg(
        n=('y_true', 'size'), mean_true=('y_true', 'mean'), mean_pred=('y_pred', 'mean')
    )
    table['rmse'] = df.groupby(bins, observed=True).apply(
        lambda g: np.sqrt(np.mean((g.y_pred - g.y_true) ** 2)), include_groups=False
    )

    print('\nBy true-score bin:')
    print(table.round(1).to_string())
    return resid

def plot_residuals(resid, tag):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(resid, bins=40, color='#4477aa')
    ax[0].axvline(0, color='k', lw=1)
    ax[0].set_xlabel('residual = predicted - true (points)')
    ax[0].set_ylabel('photos')
    ax[0].set_title('Residual distribution')
    ax[1].hist(np.abs(resid), bins=40, color='#cc6677')
    ax[1].set_xlabel('absolute error (points)')
    ax[1].set_title('Absolute error distribution')

    fig.tight_layout()
    out = f'residual_hist_{tag}.png'
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('wrote', out)

def plot_worst(df, img_dir, tag, k):
    """row 1: biggest under prediction (true >> pred)
       row 2: biggest over prediction"""
    df = df.assign(err=df['y_pred'] - df['y_true'])

    under = df.nsmallest(k, 'err')  # most negative residual
    over = df.nlargest(k, 'err')    # most positive residual

    fig, axes = plt.subplots(2, k, figsize=(2.6 * k, 6.6))
    axes = np.atleast_2d(axes)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.02, hspace=0.45, wspace=0.08)

    size = 320  # every photo is fitted onto the same square tile
    for r, (rows, title) in enumerate([(under, 'Under-predicted (true score far above prediction)'),
                                       (over, 'Over-predicted (true score far below prediction)')]):
        # row heading in its own band above the row, centered on the figure
        y_top = axes[r, 0].get_position().y1
        fig.text(0.5, y_top + 0.08, title, ha='center', va='bottom', fontsize=12, weight='bold')

        for c in range(k):
            ax = axes[r, c]
            ax.axis('off')
            if c >= len(rows):
                continue
            row = rows.iloc[c]
            path = os.path.join(img_dir, f'{row.Id}.jpg')

            if os.path.exists(path):
                img = Image.open(path).convert('RGB')
                img.thumbnail((size, size))
                tile = Image.new('RGB', (size, size), (255, 255, 255))
                tile.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
                ax.imshow(tile)
            else:
                ax.text(0.5, 0.5, 'image\nnot found', ha='center', va='center')
            ax.set_title(f'true {row.y_true:.0f}\npred {row.y_pred:.0f}', fontsize=10, pad=4)

    out = f'worst_{tag}.png'
    fig.savefig(out, dpi=150)
    plt.close(fig)

    print('wrote', out)
    print('\nIds shown:')
    print(pd.concat([under, over])[['Id', 'y_true', 'y_pred']].round(1).to_string(index=False))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True, help='CSV with Id,y_true,y_pred')
    ap.add_argument('--tag', required=True, help='label used in output file names')
    ap.add_argument('--img-dir', default='train/')
    ap.add_argument('--k', type=int, default=4, help='images per row (under and over)')
    args = ap.parse_args()

    df = pd.read_csv(args.pred)
    missing = {'Id', 'y_true', 'y_pred'} - set(df.columns)
    if missing:
        raise SystemExit(f'{args.pred} is missing columns: {missing}')
    if df['y_true'].max() <= 1.0:
        raise SystemExit('y_true looks like it is on a 0-1 scale; convert to points (x100) first')

    resid = summarize(df)
    plot_residuals(resid, args.tag)
    plot_worst(df, args.img_dir, args.tag, args.k)

if __name__ == '__main__':
    main()