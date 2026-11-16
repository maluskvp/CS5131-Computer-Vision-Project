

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
      self.cnn = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
      # freeze pretrained layers (done to avoid fine-tuning overfitting issue)
      for param in self.cnn.parameters():
        param.requires_grad = False
      # Unfreeze layer4
      for param in self.cnn.layer4.parameters():
        param.requires_grad = True        

      cnn_out_features = self.cnn.fc.in_features
      self.cnn.fc = nn.Identity()
      
      self.meta_branch = nn.Sequential(
          nn.Linear(num_meta_features, 32), nn.ReLU(),
          nn.Linear(32, 16), nn.ReLU()
      )
      self.regressor = nn.Sequential(
          nn.Linear(cnn_out_features + 16, hidden_dim),
          nn.BatchNorm1d(hidden_dim),
          nn.ReLU(),
          nn.Dropout(0.4),
          nn.Linear(hidden_dim, 1),
          nn.Sigmoid() # Forces predictions into the [0, 1] range
      )

  def forward(self, image, metadata):
      img_features = self.cnn(image)
      meta_features = self.meta_branch(metadata)
      combined = torch.cat((img_features, meta_features), dim=1)
      return self.regressor(combined)

if __name__ == "__main__":
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print(f"Training on device: {device}")

  seed = 42

  train_transforms = transforms.Compose([
      transforms.Resize((224, 224)),
      transforms.RandomHorizontalFlip(p=0.5),
      transforms.RandomRotation(10),
      transforms.RandomAffine( # random zooming
          degrees=0,
          scale=(0.9, 1.1)
      ),
      transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15
      ),
      transforms.ToTensor(),
      transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
  ])

  val_transforms = transforms.Compose([
      transforms.Resize((224,224)),
      transforms.ToTensor(),
      transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229, 0.224, 0.225])
  ])

  train_dataset = PetFinderDataset(csv_file='random_train.csv', img_dir='train/', transform=train_transforms)
  val_dataset = PetFinderDataset(csv_file="random_val.csv", img_dir="train/", transform=val_transforms)

  generator = torch.Generator()
  generator.manual_seed(seed)
  
  train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2, pin_memory=True, generator=generator)
  val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False,num_workers=2, pin_memory=True)


  model = PetFinderNet().to(device)
  criterion = nn.MSELoss()
  optimizer = torch.optim.Adam(([
    {"params": model.cnn.layer4.parameters(), "lr": 1e-6},
    {"params": model.regressor.parameters(), "lr": 1e-4},
    {"params": model.meta_branch.parameters(), "lr": 1e-4}
  ]), weight_decay=1e-4)    

  model.load_state_dict(torch.load("best_model.pth"))

    # # EVAL TEST ON BEST MODEL

  # Initialize test data
  test_transform = transforms.Compose([
      transforms.Resize((224,224)),
      transforms.ToTensor(),
      transforms.Normalize(mean=[0.495,0.456,0.406], std=[0.229, 0.224, 0.225])
  ])

  test_dataset = PetFinderDataset(csv_file="random_test.csv", img_dir="train/", transform=test_transform)
  test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

  model.eval()
  results = []

  batch = next(iter(test_loader))

  print(type(batch))
  print(len(batch))

  for i, item in enumerate(batch):
    if torch.is_tensor(item):
        print(f"Item {i}: Shape = {item.shape}")
    else:
        print(f"Item {i}: Type = {type(item)}")

  print("Test dataset size:", len(test_loader.dataset))
  print("Number of test batches:", len(test_loader))
  print("Test CSV rows:", len(test_dataset.df))

  with torch.no_grad():
      for batch_idx, (imgs, metas, targets) in enumerate(test_loader):
          imgs = imgs.to(device)
          metas = metas.to(device)

          preds = model(imgs, metas).cpu().numpy().flatten()
          results.extend(np.clip(preds, 0, 100))
  final_results = np.array(results) * 100

  submission = pd.DataFrame({
     "Id": test_dataset.df["Id"],
     "Pawpularity": final_results
  })

  submission.to_csv("submission.csv", index=False)