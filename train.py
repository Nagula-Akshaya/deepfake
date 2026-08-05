import torch
from torch.utils.data import DataLoader
from utils.dataset_loader import DeepfakeDataset
from models.vit_lstm_model import DeepfakeModel

print("Loading dataset...")
dataset = DeepfakeDataset("frames/")
print("Dataset size:", len(dataset))

from torch.utils.data import DataLoader
loader = DataLoader(dataset, batch_size=2, shuffle=True)

print("Creating model...")
model = DeepfakeModel()

print("Starting training...")
criterion = torch.nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

for epoch in range(5):
    for imgs, labels in loader:
        imgs = imgs.unsqueeze(1)  # fake sequence

        outputs = model(imgs)
        loss = criterion(outputs.squeeze(), labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch} Loss: {loss.item()}")

torch.save(model.state_dict(), "model.pth")