# Model
from model import YOLOv8Lite as TheModel

# Training function
from train import train_model as the_trainer

# Prediction function
from predict import predict_function as the_predictor

# Dataset + dataloader
from dataset import BrainTumorDataset as TheDataset
from dataset import get_dataloader as the_dataloader

# Config values
from config import batch_size as the_batch_size
from config import epochs as total_epochs