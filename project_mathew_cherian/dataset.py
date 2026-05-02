import os
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from config import resize_x, resize_y


# -------- Load YOLO label --------
def load_label(label_path):
    if not os.path.exists(label_path):
        return None
    
    with open(label_path, "r") as f:
        line = f.readline().strip().split()
    
    cls = int(line[0])
    values = list(map(float, line[1:]))
    x, y, w, h = values[:4]
    
    return cls, x, y, w, h


# -------- Create target --------
def create_target(cls, x, y, w, h):
    bbox = torch.tensor([x, y, w, h], dtype=torch.float32)
    label = torch.tensor(cls, dtype=torch.long)
    return bbox, label


# -------- Dataset --------
class BrainTumorDataset(Dataset):
    def __init__(self, root_dir, split="train"):
        self.image_dir = os.path.join(root_dir, split, "images")
        self.label_dir = os.path.join(root_dir, split, "labels")

        self.images = [f for f in os.listdir(self.image_dir) if f.endswith(".jpg")]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        img_path = os.path.join(self.image_dir, img_name)
        label_path = os.path.join(self.label_dir, img_name.replace(".jpg", ".txt"))

        # read image
        image = cv2.imread(img_path)
        image = cv2.resize(image, (resize_x, resize_y))
        image = torch.tensor(image).permute(2, 0, 1).float() / 255.0

        # read label
        label_data = load_label(label_path)

        if label_data is None:
            bbox = torch.zeros(4)
            label = torch.tensor(0)
        else:
            cls, x, y, w, h = label_data
            bbox, label = create_target(cls, x, y, w, h)

        return image, (bbox, label)


# -------- DataLoader --------
def get_dataloader(dataset, batch_size):
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)