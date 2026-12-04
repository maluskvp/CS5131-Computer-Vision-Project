import copy
import os
import torch
import torch.nn as nn
import torchvision.models as models
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from PIL import Image
import matplotlib.pyplot as plt
import random
import time

# Dataset setup 
class PetFinderDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None, frac=1.0, seed=42):
      self.df = pd.read_csv(csv_file)
      if frac < 1.0:
          bins = pd.qcut(self.df['Pawpularity'], q=10, duplicates='drop')
          self.df,_ = train_test_split(self.df, train_size=frac, stratify=bins, random_state=seed)
          self.df = self.df.reset_index(drop=True)
      self.img_dir = img_dir
      self.transform = transform
      self.meta_cols = [
          'Subject Focus', 'Eyes', 'Face', 'Near', 'Action', 'Accessory', 
          'Group', 'Collage', 'Human', 'Occlusion', 'Info', 'Blur'
      ]

    def __len__(self):
      return len(self.df)

    def __getitem__(self, idx):
      if torch.is_tensor(idx): idx = idx.tolist()
      img_name = self.df.iloc[idx]['Id']
      img_path = os.path.join(self.img_dir, f"{img_name}.jpg")
      image = Image.open(img_path).convert('RGB')
      if self.transform: image = self.transform(image)
          
      metadata_tensor = torch.tensor(self.df.iloc[idx][self.meta_cols].values.astype('float32'))
      if 'Pawpularity' in self.df.columns:
        target_tensor = torch.tensor([self.df.iloc[idx]['Pawpularity'].astype('float32')])

        target = self.df.iloc[idx]['Pawpularity'].astype('float32')
        target_tensor = torch.tensor([target / 100.0])
        
        return image, metadata_tensor, target_tensor
      return image, metadata_tensor

# CNN model
import torch
import torch.nn as nn
from torchvision import models


class PetFinderNet(nn.Module):
    def __init__(self, num_meta_features=12, hidden_dim=128):
        super().__init__()
        self.cnn = models.swin_b(weights=models.Swin_B_Weights.DEFAULT)

        # Freeze all pretrained layers
        for param in self.cnn.parameters():
            param.requires_grad = False

        # Unfreeze the final Swin stage and its trailing LayerNorm
        for param in self.cnn.features[7].parameters():
            param.requires_grad = True
        for param in self.cnn.norm.parameters():
            param.requires_grad = True


        img_feature_dim = self.cnn.head.in_features
        self.cnn.head = nn.Identity()

        self.meta_branch = nn.Sequential(
            nn.Linear(num_meta_features, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
        )

        self.regressor = nn.Sequential(
            nn.Linear(img_feature_dim + 32, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, image, metadata):
        img_features = self.cnn(image)
        meta_features = self.meta_branch(metadata)
        combined = torch.cat((img_features, meta_features), dim=1)
        return self.regressor(combined)

# Main function/running training
if __name__ == "__main__":
  start_time = time.perf_counter()
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print(f"Training on device: {device}")

  # set seed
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
      transforms.RandomAffine( # random zooming
          degrees=0,
          scale=(0.9, 1.1)
      ),
      transforms.RandomRotation(10),
      transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15
      ),
      transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
  ])

  val_transforms = transforms.Compose([
      transforms.Resize((224,224)),
      transforms.ToTensor(),
      transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229, 0.224, 0.225])
  ])

  FRACS = [0.10, 0.25, 0.50, 1.0]
  results = []

  for frac in FRACS:
    train_dataset = PetFinderDataset(csv_file='splits/data/splits/grouped_train.csv', img_dir='train/', transform=train_transforms, frac = frac, seed=seed)
    print(f"seed {seed} frac {frac}: n_train={len(train_dataset)}, mean={train_dataset.df.Pawpularity.mean():.1f}")
    val_dataset = PetFinderDataset(csv_file="splits/data/splits/grouped_val.csv", img_dir="train/", transform=val_transforms)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2, pin_memory=True, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False,num_workers=2, pin_memory=True)


  model = PetFinderNet().to(device)
  criterion = nn.BCEWithLogitsLoss()

  optimizer = torch.optim.Adam([
      {
          "params": list(model.cnn.features[7].parameters()) + list(model.cnn.norm.parameters()),
          "lr": 1e-5
      },
      {
          "params": model.meta_branch.parameters(),
          "lr": 1e-4
      },
      {
          "params": model.regressor.parameters(),
          "lr": 1e-4
      }
  ], weight_decay=1e-4)

  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
      optimizer,
      mode='min',
      factor=0.5,
      patience=2,
      min_lr=[1e-7, 1e-6, 1e-6]
  )
  best_rmse = np.inf
  best_model_weights = None
  patience = 7
  no_improvement_count = 0
  delta = 1e-4

  # THE TRAINING LOOP
  epochs = 30
  train_rmse_history = []
  val_rmse_history = []

  for epoch in range(epochs):
    model.train()

    running_squared_error = 0.0
    running_abs_error = 0.0
    train_total = 0

    for batch_idx, (images, meta, targets) in enumerate(train_loader):
        images = images.to(device)
        meta = meta.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        logits = model(images, meta)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        preds = torch.sigmoid(logits.detach())
        sq_err = (preds - targets) ** 2
        abs_err = torch.abs(preds - targets)

        batch_rmse = torch.sqrt(torch.mean(sq_err)).item() * 100.0
        batch_mae = torch.mean(abs_err).item() * 100.0

        running_squared_error += torch.sum(sq_err).item()
        running_abs_error += torch.sum(abs_err).item()
        train_total += targets.numel()

        if batch_idx % 50 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] Train Batch [{batch_idx}/{len(train_loader)}] "
                  f"BCE Loss: {loss.item():.4f} | Train RMSE: {batch_rmse:.4f} | Train MAE: {batch_mae:.4f}")

      model.eval()
      val_squared_error = 0.0
      val_absolute_error = 0.0
      val_total = 0

      with torch.no_grad():
        for batch_idx, (images, meta, targets) in enumerate(val_loader):
          images = images.to(device)
          meta = meta.to(device)
          targets = targets.to(device)

        logits = model(images, meta)
        preds = torch.sigmoid(logits)

        sq_err = (preds - targets) ** 2
        abs_err = torch.abs(preds - targets)

        val_batch_rmse = torch.sqrt(torch.mean(sq_err)).item() * 100.0
        val_batch_mae = torch.mean(abs_err).item() * 100.0

        val_squared_error += torch.sum(sq_err).item()
        val_absolute_error += torch.sum(abs_err).item()
        val_total += targets.numel()

        if batch_idx % 9 == 0:
          print(f"Epoch [{epoch+1}/{epochs}] Val Batch [{batch_idx}/{len(val_loader)}] "
                f"Val RMSE: {val_batch_rmse:.4f} | Val MAE: {val_batch_mae:.4f}")

    val_avg_rmse = np.sqrt(val_squared_error / val_total)
    val_avg_mae = val_absolute_error / val_total
    train_avg_rmse = np.sqrt(running_squared_error / train_total)
    train_avg_mae = running_abs_error / train_total

    print(f"--- Epoch {epoch+1} Train Avg RMSE: {train_avg_rmse * 100:.4f} | "
          f"Train Avg MAE: {train_avg_mae * 100:.4f} | "
          f"Val Avg RMSE: {val_avg_rmse * 100:.4f} | "
          f"Val Avg MAE: {val_avg_mae * 100:.4f} ---")

    # Store on 0-100 scale so the plot matches the printed logs
    val_rmse_history.append(val_avg_rmse * 100.0)
    train_rmse_history.append(train_avg_rmse * 100.0)

      scheduler.step(val_avg_rmse)

    if val_avg_rmse < best_rmse - delta:
      best_rmse = val_avg_rmse
      no_improvement_count = 0
      best_model_weights = copy.deepcopy(model.state_dict())
      print(f"Current best Val RMSE = {best_rmse * 100:.4f}")
    else:
      no_improvement_count += 1

    if no_improvement_count >= patience:
        print(f"No improvements early stopping at epoch {epoch+1}")
        break
    
  if best_model_weights is not None:
      torch.save(best_model_weights, "best_model.pth")
      model.load_state_dict(best_model_weights)
      print("Saved best model weights to best_model.pth")  
  end_time = time.perf_counter()
  elapsed_seconds = end_time - start_time
  elapsed_hours = elapsed_seconds / 3600
  num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
  gpu_hours = elapsed_hours * num_gpus

  print(f"Elapsed Time: {elapsed_seconds:.2f} seconds ({elapsed_hours:.6f} hours)")
  print(f"GPUs Used:    {num_gpus}")
  print(f"Total Cost:   {gpu_hours:.6f} GPU-hours")

  plt.figure(figsize=(10, 5))
  plt.plot(train_rmse_history, label='Training RMSE')
  plt.plot(val_rmse_history, label='Validation RMSE')
  plt.xlabel('Epoch')
  plt.ylabel('RMSE (0-100 scale)')
  plt.title('Training vs Validation RMSE')
  plt.legend()
  plt.grid()
  plt.show()

  model.load_state_dict(torch.load("best_model.pth"))

  test_transform = transforms.Compose([
      transforms.Resize((224, 224)),
      transforms.ToTensor(),
      transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
  ])

  test_dataset = PetFinderDataset(csv_file="random_test.csv", img_dir="train/", transform=test_transform)
  test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

  model.eval()
  test_squared_error = 0.0
  test_absolute_error = 0.0
  test_total = 0

  with torch.no_grad():
     for batch_idx, (images, meta, targets) in enumerate(val_loader):
        images = images.to(device)
        meta = meta.to(device)
        targets = targets.to(device)

          logits = model(imgs, metas)
          preds = torch.sigmoid(logits)

          sq_err = (preds - targets) ** 2
          abs_err = torch.abs(preds - targets)

          test_batch_rmse = torch.sqrt(torch.mean(sq_err)).item() * 100.0
          test_batch_mae = torch.mean(abs_err).item() * 100.0

          test_squared_error += torch.sum(sq_err).item()
          test_absolute_error += torch.sum(abs_err).item()
          test_total += targets.numel()

          if batch_idx % 9 == 0:
            print(f"Test Batch [{batch_idx}/{len(test_loader)}] "
                  f"Test RMSE: {test_batch_rmse:.4f} | Test MAE: {test_batch_mae:.4f}")

  test_best_model_avg_rmse = np.sqrt(test_squared_error / test_total) * 100.0
  test_best_model_avg_mae = (test_absolute_error / test_total) * 100.0
  print(f"Test RMSE: {test_best_model_avg_rmse:.4f} | Test MAE: {test_best_model_avg_mae:.4f}")


end_time = time.perf_counter()

elapsed_seconds = end_time - start_time
elapsed_hours = elapsed_seconds / 3600

num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1

gpu_hours = elapsed_hours * num_gpus

print(f"Elapsed Time: {elapsed_seconds:.2f} seconds ({elapsed_hours:.6f} hours)")
print(f"GPUs Used:    {num_gpus}")
print(f"Total Cost:   {gpu_hours:.6f} GPU-hours")