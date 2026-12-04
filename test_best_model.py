import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from PIL import Image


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
        if 'Pawpularity' in self.df.columns:
            target = self.df.iloc[idx]['Pawpularity'].astype('float32')
            target_tensor = torch.tensor([target / 100.0])
            return image, metadata_tensor, target_tensor
        return image, metadata_tensor


class PetFinderNet(nn.Module):
    def __init__(self, num_meta_features=12, hidden_dim=128):
        super().__init__()
        # weights=None avoids re-downloading ImageNet weights since we load best_model.pth
        self.cnn = models.swin_b(weights=None)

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


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running inference on device: {device}")

    model = PetFinderNet().to(device)
    model.load_state_dict(torch.load("best_model.pth", map_location=device, weights_only=True))
    model.eval()

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_dataset = PetFinderDataset(
        csv_file="test.csv",
        img_dir="test/",
        transform=test_transform
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

    print("Test dataset size:", len(test_loader.dataset))
    print("Number of test batches:", len(test_loader))
    print("Test CSV rows:", len(test_dataset.df))

    results = []
    with torch.no_grad():
        for batch in test_loader:
            imgs = batch[0].to(device)
            metas = batch[1].to(device)

            logits = model(imgs, metas)
            preds = torch.sigmoid(logits).cpu().numpy().flatten() * 100.0
            results.extend(np.clip(preds, 0.0, 100.0))

    submission = pd.DataFrame({
        "Id": test_dataset.df["Id"],
        "Pawpularity": results
    })
    submission.to_csv("submission.csv", index=False)
    print("Saved submission.csv successfully.")
    print(submission.head())