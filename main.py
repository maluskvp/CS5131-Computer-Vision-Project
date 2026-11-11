import os
import torch
import torch.nn as nn
import torchvision.models as models
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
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
        target_tensor = torch.tensor([self.df.iloc[idx]['Pawpularity'].astype('float32')])

        target = self.df.iloc[idx]['Pawpularity'].astype('float32')
        target_tensor = torch.tensor([target / 100.0])
        
        return image, metadata_tensor, target_tensor

# CNN model
class PetFinderNet(nn.Module):
    def __init__(self, num_meta_features=12, hidden_dim=128):
        super(PetFinderNet, self).__init__()
        self.cnn = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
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

# MAin function/running training
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = PetFinderDataset(csv_file='train.csv', img_dir='train/', transform=train_transforms)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)

    model = PetFinderNet().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

  # THE TRAINING LOOP 
    epochs = 20
    for epoch in range(epochs):
        model.train()
        
        running_rmse = 0.0
        running_mae = 0.0
        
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
            running_rmse += batch_rmse
            
            batch_mae = torch.mean(torch.abs(predictions - targets)).item() * 100.0
            running_mae += batch_mae
            
            if batch_idx % 50 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] Batch [{batch_idx}/{len(train_loader)}] "
                      f"RMSE: {batch_rmse:.4f} | MAE: {batch_mae:.4f}")
                
        
        avg_rmse = running_rmse / len(train_loader)
        avg_mae = running_mae / len(train_loader)
        print(f"--- Epoch {epoch+1} Average RMSE: {avg_rmse:.4f} | Average MAE: {avg_mae:.4f} ---")