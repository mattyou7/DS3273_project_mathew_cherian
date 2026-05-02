import torch
import torch.nn as nn
import torch.optim as optim
from config import learning_rate
import os


# -------- Loss Function --------
def loss_fn(pred_bbox, pred_cls, target_bbox, target_cls):
    bbox_loss = nn.MSELoss()(pred_bbox, target_bbox)
    cls_loss = nn.CrossEntropyLoss()(pred_cls, target_cls)
    return bbox_loss + cls_loss


# -------- Training Function --------
def train_model(model, num_epochs, train_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    model.train()

    for epoch in range(num_epochs):
        total_loss = 0

        for images, targets in train_loader:
            images = images.to(device)

            target_bbox, target_cls = targets
            target_bbox = target_bbox.to(device)
            target_cls = target_cls.to(device)

            # forward
            pred_bbox, pred_cls = model(images)

            loss = loss_fn(pred_bbox, pred_cls, target_bbox, target_cls)

            # backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss:.4f}")

    # -------- Save model --------
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/final_weights.pth")

    return model