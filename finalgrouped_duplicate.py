import os
import torch
import torch.nn as nn
import torchvision.models as models
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import random
import time

# Dataset setup 
class PetFinderDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
      self.df = pd.read_csv(csv_file)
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
        self.cnn = models.swin_t(weights=models.Swin_T_Weights.DEFAULT)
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
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

  val_transforms = transforms.Compose([
      transforms.Resize((224,224)),
      transforms.ToTensor(),
      transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229, 0.224, 0.225])
  ])

  val_dataset = PetFinderDataset(csv_file="splits/data/splits/grouped_val.csv", img_dir="train/", transform=val_transforms)
  val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False,num_workers=2, pin_memory=True)

  
  print(f"Training on device: {device}")

  # set seed
  seed = 42

  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)

  if torch.cuda.is_available():
      print(torch.cuda.get_device_name(0))
      torch.cuda.manual_seed_all(seed)

  model = PetFinderNet().to(device)

  df = pd.read_csv("generalization_results.csv")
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