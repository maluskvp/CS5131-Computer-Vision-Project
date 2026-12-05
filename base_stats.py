import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

train_df = pd.read_csv("splits/data/splits/random_train.csv")
val_df = pd.read_csv("splits/data/splits/random_val.csv")
test_df = pd.read_csv("splits/data/splits/random_test.csv")

target_col = "Pawpularity"

train_mean = train_df[target_col].mean()
train_std = train_df[target_col].std()

train_rmse = np.sqrt(np.mean((train_df[target_col] - train_mean) ** 2))
val_rmse = np.sqrt(np.mean((val_df[target_col] - train_mean) ** 2))
test_rmse = np.sqrt(np.mean((test_df[target_col] - train_mean) ** 2))

all_targets = pd.concat([train_df[target_col], val_df[target_col], test_df[target_col]])
overall_mean = all_targets.mean()
overall_std = all_targets.std()

print(f"Overall -> Mean: {overall_mean:.2f} | Std: {overall_std:.2f}")
print(f"Train   -> Mean: {train_mean:.2f} | Std: {train_std:.2f} | Baseline RMSE: {train_rmse:.2f}")
print(f"Val     -> Baseline RMSE (predicting train mean): {val_rmse:.2f}")
print(f"Test    -> Baseline RMSE (predicting train mean): {test_rmse:.2f}\n")

print(
    f"The mean is about {train_mean:.2f} and the standard deviation is about {train_std:.2f}. "
    f"Predicting the mean gives an RMSE of about {test_rmse:.2f}, which is the number to beat."
)

# Histogram breaking down Pawpularity distribution by split
bins = np.linspace(0, 100, 26)  # 4-point bins across 0-100

plt.figure(figsize=(10, 5))
plt.hist(train_df[target_col], bins=bins, density=True, alpha=0.5, label=f"Train (n={len(train_df)})")
plt.hist(val_df[target_col], bins=bins, density=True, alpha=0.5, label=f"Val (n={len(val_df)})")
plt.hist(test_df[target_col], bins=bins, density=True, alpha=0.5, label=f"Test (n={len(test_df)})")

plt.axvline(train_mean, color="black", linestyle="--", linewidth=1.5, label=f"Train Mean ({train_mean:.2f})")

plt.title("Distribution of Pet Pawpularity Scores by Split")
plt.xlabel("Pawpularity Score")
plt.ylabel("Density")
plt.xlim(0, 100)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()