import torch
import torch.nn as nn
import torch.nn.functional as F


class YOLOv8Lite(nn.Module):
    def __init__(self):
        super(YOLOv8Lite, self).__init__()

        # Backbone (simple CNN)
        self.conv1 = nn.Conv2d(3, 16, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, stride=2, padding=1)

        # Head
        self.fc1 = nn.Linear(64 * 28 * 28, 128)

        # Output layers
        self.bbox_head = nn.Linear(128, 4)   # x, y, w, h
        self.cls_head = nn.Linear(128, 4)    # classes (adjust if needed)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        x = torch.flatten(x, start_dim=1)

        x = F.relu(self.fc1(x))

        bbox = self.bbox_head(x)
        cls = self.cls_head(x)

        return bbox, cls