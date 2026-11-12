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
        self.cnn = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # freeze pretrained layers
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

# Main function/running training
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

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
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False,num_workers=2, pin_memory=True)


    model = PetFinderNet().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(([
      {"params": model.cnn.layer4.parameters(), "lr": 1e-6},
      # {"params": model.cnn.layer3.parameters(), "lr": 1e-6},
      {"params": model.regressor.parameters(), "lr": 1e-4},
      {"params": model.meta_branch.parameters(), "lr": 1e-4}
    ]), weight_decay=1e-4)

    best_rmse = np.inf

  # THE TRAINING LOOP 
    epochs = 20
    train_rmse_history = []
    val_rmse_history = []
    for epoch in range(epochs):
      model.train()
      # Keep ResNet18 BatchNorm layers in evaluation mode (keeps the statistics fixed)
      for module in model.cnn.modules():
        if isinstance(module, nn.BatchNorm2d):
          module.eval()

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
          # train_rmse_history.append(batch_rmse)
          # running_rmse += batch_rmse
          running_rmse += torch.sum((predictions - targets) ** 2).item()
          
          running_mae += torch.sum(torch.abs(predictions - targets)).item()
          batch_mae = torch.mean(torch.abs(predictions - targets)).item() * 100.0
          train_total += targets.numel()
          # running_mae += batch_mae
          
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
      print(f"--- Epoch {epoch+1} Train Avg RMSE: {train_avg_rmse * 100:.4f} | Train Avg MAE: {train_avg_mae * 100:.4f} | Val Avg RMSE: {val_avg_rmse* 100} | Val Avg MAE: {val_avg_mae*100} ---")

      # store the avg rmse for plot
      val_rmse_history.append(val_avg_rmse)
      train_rmse_history.append(train_avg_rmse)
      
      # get the best model based on validation
      if val_avg_rmse < best_rmse:
        best_rmse = val_avg_rmse
        torch.save(model.state_dict(), "best_model.pth")
        print(f"Current best rmse = {best_rmse}")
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
    plt.show()

    
    #load best model
    # model.load_state_dict(torch.load("best_model.pth"))

    # # EVAL TEST ON BEST MODEL

    # # Initialize test data
    # test_transform = transforms.Compose([
    #     transforms.Resize((224,224)),
    #     transforms.ToTensor(),
    #     transforms.Normalize(mean=[0.495,0.456,0.406], std=[0.229, 0.224, 0.225])
    # ])

    # test_dataset = PetFinderDataset(csv_file="test.csv", img_dir="test/", transform=test_transform)
    # test_loader = DataLoader(train_dataset, batch_size=32, shuffle=False, num_workers=2)

    # model.eval()
    # results = []

    # with torch.no_grad():
    #     for batch_idx, (images, meta) in enumerate(test_loader):
    #         imgs = imgs.to(device)
    #         metas = metas.to(device)

    #         preds = model(imgs, metas).cpu().numpy().flatten()
    #         results.extend(np.clip(preds, 0, 100))

    # test_dataset.df['Pawpularity'] = results
