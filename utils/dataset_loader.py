import os
import cv2
import torch
from torch.utils.data import Dataset

class DeepfakeDataset(Dataset):
    def __init__(self, root_dir):
        self.data = []
        self.labels = []

        for label, folder in enumerate(['real', 'fake']):
            path = os.path.join(root_dir, folder)

            for video in os.listdir(path):
                video_path = os.path.join(path, video)

                for img in os.listdir(video_path):
                    self.data.append(os.path.join(video_path, img))
                    self.labels.append(label)
        self.data = self.data[:2000]
        self.labels = self.labels[:2000]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = cv2.imread(self.data[idx])
        img = cv2.resize(img, (224, 224))
        img = torch.tensor(img).permute(2,0,1).float()/255.0

        label = torch.tensor(self.labels[idx]).float()
        return img, label