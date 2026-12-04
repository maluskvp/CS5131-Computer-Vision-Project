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
class PetFinderNet(nn.Module):
    def __init__(self, num_meta_features=12, hidden_dim=128):
        super(PetFinderNet, self).__init__()
        self.cnn = models.swin_b(weights=models.Swin_T_Weights.DEFAULT)
        # # freeze pretrained layers (done to avoid fine-tuning overfitting issue)
        for param in self.cnn.parameters():
          param.requires_grad = False
        # Unfreeze the final Swin stage
        for param in self.cnn.features[7].parameters():
            param.requires_grad = True      

        self.cnn.head = nn.Identity()
        
        self.meta_branch = nn.Sequential(
            nn.Linear(num_meta_features, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        self.regressor = nn.Sequential(
            nn.Linear(768 + 32, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1)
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
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam([
        {
            "params": model.cnn.features[7].parameters(),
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
    patience = 7
    no_improvement_count = 0
    delta = 1e-4

  # THE TRAINING LOOP 
    epochs = 30
    train_rmse_history = []
    val_rmse_history = []

    best_epoch, best_train_rmse, best_val_mae = 0, None, None

    for epoch in range(epochs):
      model.train()

      running_rmse = 0.0
      running_mae = 0.0
      train_total = 0
      
      for batch_idx, (images, meta, targets) in enumerate(train_loader):
          images = images.to(device)
          meta = meta.to(device)
          targets = targets.to(device)
          
          optimizer.zero_grad()
          
          predictions = model(images, meta)
          
          loss = criterion(predictions, targets)
          loss.backward()
          optimizer.step()
          
          batch_rmse = torch.sqrt(loss).item() * 100.0
          running_rmse += torch.sum((predictions - targets) ** 2).item()
          
          running_mae += torch.sum(torch.abs(predictions - targets)).item()
          batch_mae = torch.mean(torch.abs(predictions - targets)).item() * 100.0
          train_total += targets.numel()
          
          if batch_idx % 50 == 0:
              print(f"Epoch [{epoch+1}/{epochs}] Train Batch [{batch_idx}/{len(train_loader)}] "
                    f"Train RMSE: {batch_rmse:.4f} | Train MAE: {batch_mae:.4f}")

      model.eval()
      val_squared_error = 0.0
      val_absolute_error = 0.0
      val_total = 0

      with torch.no_grad():
        for batch_idx, (images, meta, targets) in enumerate(val_loader):
          images = images.to(device)
          meta = meta.to(device)
          targets = targets.to(device)

          predictions = model(images, meta)

          loss = criterion(predictions, targets)

          val_batch_rmse = torch.sqrt(loss).item() * 100.0
          val_batch_mae = torch.mean(torch.abs(predictions - targets)).item() * 100.0


          val_squared_error += torch.sum((predictions - targets) ** 2).item()
          val_absolute_error += torch.sum(torch.abs(predictions - targets)).item()
          val_total += targets.numel()

          if batch_idx % 9 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] Val Batch [{batch_idx}/{len(val_loader)}] "
                  f"Val RMSE: {val_batch_rmse:.4f} | Val MAE: {val_batch_mae:.4f}")      

      # calculage avg rsme and mae for validation and train
      val_avg_rmse = np.sqrt(val_squared_error / val_total)
      val_avg_mae = val_absolute_error / val_total
      train_avg_rmse = np.sqrt(running_rmse / train_total)
      train_avg_mae = running_mae / train_total

      # print the avg rsme and mae
      print(f"--- Epoch {epoch+1} Train Avg RMSE: {train_avg_rmse * 100:.4f} | Train Avg MAE: {train_avg_mae * 100:.4f} | Val Avg RMSE: {val_avg_rmse* 100:.4f} | Val Avg MAE: {val_avg_mae*100:.4f} ---")

      # store the avg rmse for plot
      val_rmse_history.append(val_avg_rmse)
      train_rmse_history.append(train_avg_rmse)

      scheduler.step(val_avg_rmse)

      # get the best model based on validation
      if val_avg_rmse < best_rmse - delta:
        best_rmse = val_avg_rmse

        best_epoch = epoch + 1
        best_train_rmse = train_avg_rmse
        best_val_mae = val_avg_mae

        no_improvement_count = 0
        torch.save(model.state_dict(), "best_model.pth")
        torch.save(model.state_dict(), f"best_model_frac{int(frac*100):03d}.pth")
        print(f"Current best rmse = {best_rmse}")
      else:
        no_improvement_count += 1
      # stop training if no improvements
      if(no_improvement_count >= patience):
          print(f"No improvements early stopping at epoch {epoch+1}") 
          break
      
      # TRAINING DONE

    # plot RMSE
    plt.figure(figsize=(10, 5))

    plt.plot(train_rmse_history, label='Training RMSE')
    plt.plot(val_rmse_history, label='Validation RMSE')
    plt.xlabel('Epoch')
    plt.ylabel('RMSE')
    plt.title('Training vs Validation RMSE')
    plt.legend()
    plt.grid()
    #plt.show()
    plt.savefig(f"curve_frac{int(frac*100):03d}_seed{seed}.png")
    plt.close() 
    results.append({"model": "swin_t", "frac": frac, "seed": seed,"n_train": len(train_dataset), "best_epoch": best_epoch,"epochs_run": epoch + 1, "train_rmse": best_train_rmse * 100,"val_rmse": best_rmse*100, "val_mae": best_val_mae * 100})
    pd.DataFrame(results).to_csv("generalization_results.csv", index=False)  # saved every run 

  from scipy.optimize import curve_fit
  df = pd.DataFrame(results)
  g_tr = pd.read_csv('splits/data/splits/grouped_train.csv')
  g_va = pd.read_csv('splits/data/splits/grouped_val.csv')
  mean_rmse = np.sqrt(((g_va.Pawpularity - g_tr.Pawpularity.mean())**2).mean())

  print(df[["frac", "n_train", "best_epoch", "epochs_run", "train_rmse", "val_rmse", "val_mae"]])
  plt.figure(figsize=(7, 4.5))
  plt.plot(df.n_train, df.val_rmse, "o-", label="Swin-T (seed 42)")
  plt.axhline(mean_rmse, color="gray", ls="--", label=f"predict training mean ({mean_rmse:.1f})")
  plt.xscale("log"); plt.xlabel("Training images"); plt.ylabel("Validation RMSE (Pawpularity points)")
  plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
  plt.savefig("generalization_curve.png", dpi=200)

  print(df[["frac", "n_train", "val_rmse"]].assign(drop_from_prev=df.val_rmse.diff()))

  # Duplicate pairs to show data in slides of irreducible error.
  pairs = pd.read_csv("splits/data/splits/duplicate_pairs.csv")          
  tr = pd.read_csv("train.csv").set_index("Id")
  a = tr.loc[pairs["id_a"], "Pawpularity"].values
  b = tr.loc[pairs["id_b"], "Pawpularity"].values
  print("mean |score gap|:", np.abs(a - b).mean())
  print("implied noise sd:", np.sqrt(((a - b) ** 2).mean() / 2))


  # For Robustness test we will do the metadata-flag subgroup test on the best model from  the generalization experiment. The best model is the one trained on 100% of the data (frac=1.0).
  model.load_state_dict(torch.load("best_model_frac100.pth"))
  model.eval()

  flags = ["Blur", "Collage", "Group", "Human", "Occlusion"]
  flag_columns = {f: val_dataset.meta_cols.index(f) for f in flags}

  all_squared_error = 0
  all_total = 0
  robust_squared_error = {f: [0, 0] for f in flags} 
  robust_total = {f: [0, 0] for f in flags}

  with torch.no_grad():
     for batch_idx, (images, meta, targets) in enumerate(val_loader):
        images = images.to(device)
        meta = meta.to(device)
        targets = targets.to(device)

        predictions = model(images, meta)
        squared_error = (predictions - targets) ** 2
        all_squared_error += torch.sum(squared_error).item()
        all_total += targets.numel()
        for f in flags:
            flag_on  = meta[:, flag_columns[f]] == 1
            for v, mask in ((1, flag_on), (0, ~flag_on)):
                robust_squared_error[f][v] += torch.sum(squared_error[mask]).item()
                robust_total[f][v] += torch.sum(mask).item()

  print(f"All Val : n={all_total}, RMSE={np.sqrt(all_squared_error / all_total) * 100:.2f}")
  for f in flags:
      for v in [1, 0]:
          robust_avg_rmse = np.sqrt(robust_squared_error[f][v] / robust_total[f][v]) * 100
          print(f"Flag {f}={v}: n={robust_total[f][v]}, RMSE={robust_avg_rmse:.2f}")
  # #load best model
  # model.load_state_dict(torch.load("best_model.pth"))

  # # EVAL TEST ON BEST MODEL W random_test.csv

  # test_transform = transforms.Compose([
  #     transforms.Resize((224,224)),
  #     transforms.ToTensor(),
  #     transforms.Normalize(mean=[0.495,0.456,0.406], std=[0.229, 0.224, 0.225])
  # ])

  # test_dataset = PetFinderDataset(csv_file="random_test.csv", img_dir="train/", transform=test_transform)
  # test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

  # model.eval()
  # results = []

  # test_squared_error = 0
  # test_absolute_error = 0
  # test_total = 0

  # with torch.no_grad():
  #     for batch_idx, (imgs, metas, targets) in enumerate(test_loader):
  #         imgs = imgs.to(device)
  #         metas = metas.to(device)
  #         targets = targets.to(device)

  #         predictions = model(imgs, metas)

  #         loss = criterion(predictions, targets)

  #         test_batch_rmse = torch.sqrt(loss).item() * 100.0
  #         test_batch_mae = torch.mean(torch.abs(predictions - targets)).item() * 100.0


  #         test_squared_error += torch.sum((predictions - targets) ** 2).item()
  #         test_absolute_error += torch.sum(torch.abs(predictions - targets)).item()
  #         test_total += targets.numel()

  #         if batch_idx % 9 == 0:
  #           print(f"Epoch [{epoch+1}/{epochs}] Test Batch [{batch_idx}/{len(test_loader)}] "
  #                 f"Test RMSE: {test_batch_rmse:.4f} | Test MAE: {test_batch_mae:.4f}")
    
            
  # test_best_model_avg_rmse = np.sqrt(test_squared_error / test_total)
  # test_best_model_avg_mae = test_absolute_error / test_total
  # print(f"Test RMSE: {test_best_model_avg_rmse} | Test MAE: {test_best_model_avg_mae}")


  # end_time = time.perf_counter()

  # elapsed_seconds = end_time - start_time
  # elapsed_hours = elapsed_seconds / 3600

  # num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1

  # gpu_hours = elapsed_hours * num_gpus

  # print(f"Elapsed Time: {elapsed_seconds:.2f} seconds ({elapsed_hours:.6f} hours)")
  # print(f"GPUs Used:    {num_gpus}")
  # print(f"Total Cost:   {gpu_hours:.6f} GPU-hours")
