import os
import math
import random
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# 1. Dataset with AdaBoost Sample Weights
class PetFinderDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None, sample_weights=None):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.meta_cols = [
            'Subject Focus', 'Eyes', 'Face', 'Near', 'Action', 'Accessory',
            'Group', 'Collage', 'Human', 'Occlusion', 'Info', 'Blur'
        ]
        if sample_weights is None:
            self.sample_weights = np.ones(len(self.df), dtype=np.float32) / len(self.df)
        else:
            self.sample_weights = np.array(sample_weights, dtype=np.float32)

    def set_weights(self, new_weights):
        self.sample_weights = np.array(new_weights, dtype=np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        img_name = self.df.iloc[idx]['Id']
        img_path = os.path.join(self.img_dir, f"{img_name}.jpg")
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        metadata_tensor = torch.tensor(
            self.df.iloc[idx][self.meta_cols].values.astype('float32')
        )
        weight_tensor = torch.tensor([self.sample_weights[idx]], dtype=torch.float32)

        if 'Pawpularity' in self.df.columns:
            target = self.df.iloc[idx]['Pawpularity'].astype('float32')
            target_tensor = torch.tensor([target / 100.0], dtype=torch.float32)
            return image, metadata_tensor, target_tensor, weight_tensor

        return image, metadata_tensor, weight_tensor


# 2. Shared Metadata Branch
def build_meta_branch(num_meta_features=12):
    return nn.Sequential(
        nn.Linear(num_meta_features, 64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, 32),
        nn.ReLU()
    )


# 3. Adapted Vision + Metadata Models
class PetFinderSwin(nn.Module):
    def __init__(self, num_meta_features=12):
        super().__init__()
        self.cnn = models.swin_t(weights=models.Swin_T_Weights.DEFAULT)
        for param in self.cnn.parameters():
            param.requires_grad = False
        for param in self.cnn.features[7].parameters():
            param.requires_grad = True
        self.cnn.head = nn.Identity()

        self.meta_branch = build_meta_branch(num_meta_features)
        self.regressor = nn.Sequential(
            nn.Linear(768 + 32, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def get_optimizer_param_groups(self):
        return [
            {"params": self.cnn.features[7].parameters(), "lr": 1e-5},
            {"params": self.meta_branch.parameters(), "lr": 1e-4},
            {"params": self.regressor.parameters(), "lr": 1e-4},
        ]

    def forward(self, image, metadata):
        combined = torch.cat((self.cnn(image), self.meta_branch(metadata)), dim=1)
        return self.regressor(combined)


class PetFinderResNet18(nn.Module):
    def __init__(self, num_meta_features=12):
        super().__init__()
        self.cnn = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        for param in self.cnn.parameters():
            param.requires_grad = False
        for param in self.cnn.layer4.parameters():
            param.requires_grad = True
        in_features = self.cnn.fc.in_features  # 512
        self.cnn.fc = nn.Identity()

        self.meta_branch = build_meta_branch(num_meta_features)
        self.regressor = nn.Sequential(
            nn.Linear(in_features + 32, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def get_optimizer_param_groups(self):
        return [
            {"params": self.cnn.layer4.parameters(), "lr": 1e-5},
            {"params": self.meta_branch.parameters(), "lr": 1e-4},
            {"params": self.regressor.parameters(), "lr": 1e-4},
        ]

    def forward(self, image, metadata):
        combined = torch.cat((self.cnn(image), self.meta_branch(metadata)), dim=1)
        return self.regressor(combined)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, use_norm=True, dropout=0.0):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=not use_norm)]
        if use_norm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))

        layers.append(nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=not use_norm))
        if use_norm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class CustomUNetRegressor(nn.Module):
    def __init__(self, in_channels=3, num_blocks=3, base_filters=32, use_norm=True, dropout=0.1, num_meta_features=12):
        super().__init__()
        self.encoders = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        in_ch = in_channels
        for i in range(num_blocks):
            out_ch = base_filters * (2 ** i)
            self.encoders.append(ConvBlock(in_ch, out_ch, use_norm=use_norm, dropout=dropout if i > 0 else 0.0))
            in_ch = out_ch

        bottleneck_ch = base_filters * (2 ** num_blocks)
        self.bottleneck = ConvBlock(in_ch, bottleneck_ch, use_norm=use_norm, dropout=dropout)

        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        in_ch = bottleneck_ch
        for i in reversed(range(num_blocks)):
            out_ch = base_filters * (2 ** i)
            self.upconvs.append(nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2))
            self.decoders.append(ConvBlock(out_ch * 2, out_ch, use_norm=use_norm, dropout=dropout if i > 0 else 0.0))
            in_ch = out_ch

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.meta_branch = build_meta_branch(num_meta_features)
        self.regressor = nn.Sequential(
            nn.Linear(bottleneck_ch + base_filters + 32, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def get_optimizer_param_groups(self):
        return [{"params": self.parameters(), "lr": 1e-4}]

    def forward(self, image, metadata):
        skips = []
        x = image
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)

        b = self.bottleneck(x)
        x = b
        for upconv, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = upconv(x)
            x = torch.cat((skip, x), dim=1)
            x = decoder(x)

        b_feat = self.global_pool(b).flatten(1)
        d_feat = self.global_pool(x).flatten(1)
        meta_feat = self.meta_branch(metadata)
        return self.regressor(torch.cat((b_feat, d_feat, meta_feat), dim=1))


class PetFinderDNN(nn.Module):
    def __init__(self, num_meta_features=12):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d((28, 28)),
            nn.Flatten(),
            nn.Linear(3 * 28 * 28, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        self.meta_branch = build_meta_branch(num_meta_features)
        self.head = nn.Linear(128 + 32, 1)

    def get_optimizer_param_groups(self):
        return [{"params": self.parameters(), "lr": 1e-4}]

    def forward(self, image, metadata):
        combined = torch.cat((self.net(image), self.meta_branch(metadata)), dim=1)
        return self.head(combined)


class PetFinderConvNet(nn.Module):
    def __init__(self, num_meta_features=12):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((7, 7))
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.4)
        )
        self.meta_branch = build_meta_branch(num_meta_features)
        self.head = nn.Linear(128 + 32, 1)

    def get_optimizer_param_groups(self):
        return [{"params": self.parameters(), "lr": 1e-4}]

    def forward(self, image, metadata):
        img_feat = self.fc(self.features(image))
        combined = torch.cat((img_feat, self.meta_branch(metadata)), dim=1)
        return self.head(combined)


class PetFinderVGG(nn.Module):
    def __init__(self, num_meta_features=12):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((3, 3))
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 3 * 3, 512), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.5)
        )
        self.meta_branch = build_meta_branch(num_meta_features)
        self.head = nn.Linear(256 + 32, 1)

    def get_optimizer_param_groups(self):
        return [{"params": self.parameters(), "lr": 1e-4}]

    def forward(self, image, metadata):
        img_feat = self.fc(self.features(image))
        combined = torch.cat((img_feat, self.meta_branch(metadata)), dim=1)
        return self.head(combined)


# 4. MLPs
class TabularMLP(nn.Module):
    def __init__(self, variant="model_lr", input_dim=12):
        super().__init__()
        if variant == "model_lr":
            self.net = nn.Sequential(nn.Linear(input_dim, 1))
        elif variant == "model_8":
            self.net = nn.Sequential(nn.Linear(input_dim, 8), nn.ReLU(), nn.Linear(8, 1))
        elif variant == "model_16_8":
            self.net = nn.Sequential(
                nn.Linear(input_dim, 16), nn.ReLU(),
                nn.Linear(16, 8), nn.ReLU(),
                nn.Linear(8, 1)
            )
        elif variant == "model_16_8_4":
            self.net = nn.Sequential(
                nn.Linear(input_dim, 16), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(16, 8), nn.ReLU(),
                nn.Linear(8, 4), nn.ReLU(),
                nn.Linear(4, 1)
            )
        elif variant == "model_30_16_8_4":
            self.net = nn.Sequential(
                nn.Linear(input_dim, 30), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(30, 16), nn.ReLU(),
                nn.Linear(16, 8), nn.ReLU(),
                nn.Linear(8, 4), nn.ReLU(),
                nn.Linear(4, 1)
            )
        elif variant == "model_vibes":
            self.net = nn.Sequential(
                nn.Linear(input_dim, 20), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(20, 10), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(10, 10), nn.ReLU(),
                nn.Linear(10, 8), nn.ReLU(),
                nn.Linear(8, 4), nn.ReLU(),
                nn.Linear(4, 1)
            )
        else:
            raise ValueError(f"Unknown MLP variant: {variant}")

    def get_optimizer_param_groups(self):
        return [{"params": self.parameters(), "lr": 1e-3}]

    def forward(self, image, metadata):
        return self.net(metadata)


# 5. Model Factory
def build_model(model_name):
    registry = {
        "swin_t": lambda: PetFinderSwin(),
        "resnet18": lambda: PetFinderResNet18(),
        "custom_unet": lambda: CustomUNetRegressor(num_blocks=3, base_filters=32),
        "convnet": lambda: PetFinderConvNet(),
        "vgg": lambda: PetFinderVGG(),
        "dnn": lambda: PetFinderDNN(),
        "model_lr": lambda: TabularMLP("model_lr"),
        "model_8": lambda: TabularMLP("model_8"),
        "model_16_8": lambda: TabularMLP("model_16_8"),
        "model_16_8_4": lambda: TabularMLP("model_16_8_4"),
        "model_30_16_8_4": lambda: TabularMLP("model_30_16_8_4"),
        "model_vibes": lambda: TabularMLP("model_vibes"),
    }
    if model_name not in registry:
        raise ValueError(f"Unknown model_name: {model_name}")
    return registry[model_name]()


# 6. Prediction & Ensemble Utilities
@torch.no_grad()
def predict_dataset(model, loader, device):
    model.eval()
    preds_list, targets_list = [], []
    for images, meta, targets, _ in loader:
        images = images.to(device)
        meta = meta.to(device)
        preds = model(images, meta).cpu().numpy().flatten()
        preds_list.append(preds)
        targets_list.append(targets.numpy().flatten())
    return np.concatenate(preds_list), np.concatenate(targets_list)


def compute_ensemble_predictions(preds_dict, model_weights):
    total_weight = sum(model_weights.values())
    ensemble_pred = np.zeros_like(next(iter(preds_dict.values())))
    for name, preds in preds_dict.items():
        ensemble_pred += (model_weights[name] / total_weight) * preds
    return ensemble_pred


# 7. Single-Model Training Loop
def train_single_model(model, model_name, train_loader, val_loader, device, epochs=30, patience=7, delta=1e-4):
    print(f"\n{'='*70}\nStarting AdaBoost Training for Model: {model_name}\n{'='*70}")
    criterion_unweighted = nn.MSELoss()
    optimizer = torch.optim.Adam(model.get_optimizer_param_groups(), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2, min_lr=1e-7
    )

    best_rmse = np.inf
    no_improvement_count = 0
    checkpoint_path = f"best_model_{model_name}.pth"

    train_rmse_history = []
    val_rmse_history = []

    for epoch in range(epochs):
        model.train()
        running_rmse = 0.0
        running_mae = 0.0
        train_total = 0

        for batch_idx, (images, meta, targets, weights) in enumerate(train_loader):
            images = images.to(device)
            meta = meta.to(device)
            targets = targets.to(device)
            weights = weights.to(device)

            optimizer.zero_grad()
            predictions = model(images, meta)

            # AdaBoost sample-weighted MSE loss
            per_sample_se = (predictions - targets) ** 2
            weighted_loss = torch.sum(weights * per_sample_se) / (torch.sum(weights) + 1e-8)
            weighted_loss.backward()
            optimizer.step()

            # Unweighted metrics for identical epoch logging
            unweighted_loss = criterion_unweighted(predictions, targets)
            batch_rmse = torch.sqrt(unweighted_loss).item() * 100.0
            batch_mae = torch.mean(torch.abs(predictions - targets)).item() * 100.0

            running_rmse += torch.sum(per_sample_se).item()
            running_mae += torch.sum(torch.abs(predictions - targets)).item()
            train_total += targets.numel()

            if batch_idx % 50 == 0:
                print(
                    f"[{model_name}] Epoch [{epoch+1}/{epochs}] Train Batch [{batch_idx}/{len(train_loader)}] "
                    f"Train RMSE: {batch_rmse:.4f} | Train MAE: {batch_mae:.4f}"
                )

        model.eval()
        val_squared_error = 0.0
        val_absolute_error = 0.0
        val_total = 0

        with torch.no_grad():
            for batch_idx, (images, meta, targets, _) in enumerate(val_loader):
                images = images.to(device)
                meta = meta.to(device)
                targets = targets.to(device)

                predictions = model(images, meta)
                loss = criterion_unweighted(predictions, targets)

                val_batch_rmse = torch.sqrt(loss).item() * 100.0
                val_batch_mae = torch.mean(torch.abs(predictions - targets)).item() * 100.0

                val_squared_error += torch.sum((predictions - targets) ** 2).item()
                val_absolute_error += torch.sum(torch.abs(predictions - targets)).item()
                val_total += targets.numel()

                if batch_idx % 9 == 0:
                    print(
                        f"[{model_name}] Epoch [{epoch+1}/{epochs}] Val Batch [{batch_idx}/{len(val_loader)}] "
                        f"Val RMSE: {val_batch_rmse:.4f} | Val MAE: {val_batch_mae:.4f}"
                    )

        val_avg_rmse = np.sqrt(val_squared_error / val_total)
        val_avg_mae = val_absolute_error / val_total
        train_avg_rmse = np.sqrt(running_rmse / train_total)
        train_avg_mae = running_mae / train_total

        print(
            f"--- [{model_name}] Epoch {epoch+1} "
            f"Train Avg RMSE: {train_avg_rmse * 100:.4f} | Train Avg MAE: {train_avg_mae * 100:.4f} | "
            f"Val Avg RMSE: {val_avg_rmse * 100:.4f} | Val Avg MAE: {val_avg_mae * 100:.4f} ---"
        )

        train_rmse_history.append(train_avg_rmse * 100.0)
        val_rmse_history.append(val_avg_rmse * 100.0)

        scheduler.step(val_avg_rmse)

        if val_avg_rmse < best_rmse - delta:
            best_rmse = val_avg_rmse
            no_improvement_count = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(f"[{model_name}] Current best val rmse = {best_rmse * 100:.4f}")
        else:
            no_improvement_count += 1

        if no_improvement_count >= patience:
            print(f"[{model_name}] No improvements early stopping at epoch {epoch+1}")
            break

    model.load_state_dict(torch.load(checkpoint_path))
    return model, train_rmse_history, val_rmse_history, best_rmse * 100.0



# 8. Main AdaBoost.R2 Ensemble Execution
if __name__ == "__main__":
    start_time = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0))
        torch.cuda.manual_seed_all(seed)

    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.RandomAffine(degrees=0, scale=(0.9, 1.1)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    eval_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = PetFinderDataset(csv_file='random_train.csv', img_dir='train/', transform=train_transforms)
    train_eval_dataset = PetFinderDataset(csv_file='random_train.csv', img_dir='train/', transform=eval_transforms)
    val_dataset = PetFinderDataset(csv_file='random_val.csv', img_dir='train/', transform=eval_transforms)
    test_dataset = PetFinderDataset(csv_file='random_test.csv', img_dir='train/', transform=eval_transforms)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2, pin_memory=True, generator=generator)
    train_eval_loader = DataLoader(train_eval_dataset, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    # Comment/uncomment any models you want in the AdaBoost ensemble
    model_names = [
        "swin_t",
        "resnet18",
        "custom_unet",
        "convnet",
        "vgg",
        "dnn",
        "model_lr",
        "model_8",
        "model_16_8",
        "model_16_8_4",
        "model_30_16_8_4",
        "model_vibes",
    ]

    trained_models = {}
    model_weights = {}
    histories = {}
    individual_best_val = {}
    train_preds_per_model = {}
    val_preds_per_model = {}
    ensemble_train_rmse_steps = []
    ensemble_val_rmse_steps = []

    # Initialize uniform AdaBoost sample weights
    N = len(train_dataset)
    sample_weights = np.ones(N, dtype=np.float64) / N

    for name in model_names:
        train_dataset.set_weights(sample_weights)
        model = build_model(name).to(device)

        model, train_hist, val_hist, best_val = train_single_model(
            model, name, train_loader, val_loader, device, epochs=30, patience=7
        )

        trained_models[name] = model
        histories[name] = (train_hist, val_hist)
        individual_best_val[name] = best_val

        # Evaluate best checkpoint on clean train & val sets
        train_preds, train_targets = predict_dataset(model, train_eval_loader, device)
        val_preds, val_targets = predict_dataset(model, val_loader, device)
        train_preds_per_model[name] = train_preds
        val_preds_per_model[name] = val_preds

        # AdaBoost.R2 sample weight & model alpha update
        abs_errors = np.abs(train_targets - train_preds)
        max_error = np.max(abs_errors) + 1e-8
        rel_loss = abs_errors / max_error

        avg_weighted_loss = np.sum(sample_weights * rel_loss)
        avg_loss_clipped = np.clip(avg_weighted_loss, 1e-6, 0.499)

        beta = avg_loss_clipped / (1.0 - avg_loss_clipped)
        alpha = np.log(1.0 / beta)
        model_weights[name] = alpha

        sample_weights = sample_weights * (beta ** (1.0 - rel_loss))
        sample_weights /= np.sum(sample_weights)

        # Cumulative ensemble performance
        ens_train_pred = compute_ensemble_predictions(train_preds_per_model, model_weights)
        ens_val_pred = compute_ensemble_predictions(val_preds_per_model, model_weights)

        ens_train_rmse = np.sqrt(np.mean((ens_train_pred - train_targets) ** 2)) * 100.0
        ens_val_rmse = np.sqrt(np.mean((ens_val_pred - val_targets) ** 2)) * 100.0

        ensemble_train_rmse_steps.append(ens_train_rmse)
        ensemble_val_rmse_steps.append(ens_val_rmse)

        print(
            f"\n>>> AdaBoost Update [{name}] | Avg Weighted Loss: {avg_weighted_loss:.4f} | "
            f"Alpha: {alpha:.4f}"
        )
        print(
            f">>> Cumulative Ensemble ({len(trained_models)} models) | "
            f"Train RMSE: {ens_train_rmse:.4f} | Val RMSE: {ens_val_rmse:.4f}\n"
        )

    # 9. Plotting: Grid of Individual Models + Ensemble

    num_models = len(model_names)
    ncols = min(3, num_models)
    nrows = math.ceil(num_models / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows), squeeze=False)
    for idx, name in enumerate(model_names):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        tr_hist, vl_hist = histories[name]
        ax.plot(range(1, len(tr_hist) + 1), tr_hist, label='Training RMSE')
        ax.plot(range(1, len(vl_hist) + 1), vl_hist, label='Validation RMSE')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('RMSE')
        ax.set_title(f'{name} (Alpha={model_weights[name]:.2f})')
        ax.legend()
        ax.grid(True)

    # Hide any unused subplot slots
    for idx in range(num_models, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].axis('off')

    plt.suptitle('Individual Models: Training vs Validation RMSE', fontsize=15)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

    # Overall AdaBoost Ensemble Progression & Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5))

    steps = range(1, num_models + 1)
    ax1.plot(steps, ensemble_train_rmse_steps, marker='o', label='Ensemble Training RMSE')
    ax1.plot(steps, ensemble_val_rmse_steps, marker='o', label='Ensemble Validation RMSE')
    ax1.set_xticks(steps)
    ax1.set_xticklabels([f"+{name}" for name in model_names], rotation=35, ha='right')
    ax1.set_xlabel('Models Added to AdaBoost Ensemble')
    ax1.set_ylabel('RMSE')
    ax1.set_title('Overall AdaBoost Ensemble Progression')
    ax1.legend()
    ax1.grid(True)

    labels = model_names + ['AdaBoost Ensemble']
    val_scores = [individual_best_val[n] for n in model_names] + [ensemble_val_rmse_steps[-1]]
    colors = ['#4C72B0'] * num_models + ['#55A868']

    bars = ax2.bar(labels, val_scores, color=colors)
    ax2.set_ylabel('Best Validation RMSE (Lower is Better)')
    ax2.set_title('Individual Models vs. Overall Ensemble')
    ax2.tick_params(axis='x', rotation=35)
    ax2.grid(axis='y')
    for bar, score in zip(bars, val_scores):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
            f"{score:.2f}", ha='center', va='bottom', fontsize=8
        )

    plt.tight_layout()
    plt.show()

    # 10. Test Evaluation (Individual + Ensemble)
    print(f"\n{'='*70}\nEvaluating Best Models & AdaBoost Ensemble on random_test.csv\n{'='*70}")
    test_preds_per_model = {}
    test_targets = None

    for name, model in trained_models.items():
        preds, targets = predict_dataset(model, test_loader, device)
        test_preds_per_model[name] = preds
        test_targets = targets

        m_rmse = np.sqrt(np.mean((preds - targets) ** 2)) * 100.0
        m_mae = np.mean(np.abs(preds - targets)) * 100.0
        print(f"[{name}] Test RMSE: {m_rmse:.4f} | Test MAE: {m_mae:.4f} | Alpha: {model_weights[name]:.4f}")

    ens_test_pred = compute_ensemble_predictions(test_preds_per_model, model_weights)
    ens_test_rmse = np.sqrt(np.mean((ens_test_pred - test_targets) ** 2)) * 100.0
    ens_test_mae = np.mean(np.abs(ens_test_pred - test_targets)) * 100.0
    print(f"\n>>> [AdaBoost Ensemble] Test RMSE: {ens_test_rmse:.4f} | Test MAE: {ens_test_mae:.4f}")

    # Timing & GPU cost
    end_time = time.perf_counter()
    elapsed_seconds = end_time - start_time
    elapsed_hours = elapsed_seconds / 3600
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    gpu_hours = elapsed_hours * num_gpus

    print(f"\nElapsed Time: {elapsed_seconds:.2f} seconds ({elapsed_hours:.6f} hours)")
    print(f"GPUs Used:    {num_gpus}")
    print(f"Total Cost:   {gpu_hours:.6f} GPU-hours")