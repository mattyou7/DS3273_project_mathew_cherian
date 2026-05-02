# DS3273_project_mathew_cherian

# Brain Tumor Detection using CNN

# Project Overview

This project implements a deep learning pipeline to detect and classify brain tumors in MRI images. The model takes an MRI image as input and predicts the tumor class along with its bounding box location. The task is treated as an object detection problem where the input is an image (.jpg) and the output is a class label and bounding box in normalized YOLO format (x_center, y_center, width, height).

# Repository Structure

config.py contains all training hyperparameters including batch size, number of epochs, learning rate, and image dimensions. dataset.py handles label loading, dataset construction, and dataloader creation. model.py defines the CNN architecture. train.py contains the loss function and training loop and saves weights to the checkpoints folder after training. predict.py handles inference by preprocessing images and returning predicted labels and bounding boxes. interface.py exposes all components under standardized names for automated evaluation.

# Dataset

The dataset is stored inside the data/ folder and consists of image-label pairs. Each .jpg image has a corresponding .txt label file with the same name. There are 30 samples total with 10 images per class across 3 tumor categories. Each label file contains values in the format: class x_center y_center width height followed by additional segmentation annotation values. Only the first five values are used in this project and the segmentation values are ignored. The data folder serves two purposes — the braintumoryolo9 folder is used for training, while a few sample images are placed directly inside the data folder for inference testing.

# Model Architecture

The model is a lightweight CNN that predicts bounding box coordinates and class probabilities jointly. The original architecture used during full training was a deeper backbone with four convolutional blocks (32, 64, 128, 256 channels) followed by AdaptiveAvgPool2d and a two-layer linear head. This architecture was reduced for this repository because the resulting model weights exceeded GitHub's 100MB file size limit and could not be pushed to the repository. The simplified model uses three convolutional layers (16, 32, 64 channels) with stride 2 for downsampling, followed by a single fully connected layer of 128 units, with separate linear heads for bounding box regression and classification. This preserves the same overall design — a convolutional backbone with joint detection and classification output — while keeping the weight file within GitHub's size constraints. Training uses MSE loss for bounding box regression and CrossEntropyLoss for classification, with bbox loss masked out for no-tumor samples since they have no meaningful bounding box. Training parameters are defined in config.py.

# How to Run

Install dependencies using pip install torch torchvision opencv-python. Run train.py to train the model. Weights are saved automatically to checkpoints/final_weights.pth after training. Run predict.py and pass a list of image paths to predict_function along with the model to generate predictions. Each result contains the image filename, predicted class label, and bounding box coordinates.

# Analysis and Findings

Several analyses were conducted on the full trained model to understand its behaviour and limitations.

A sensitivity analysis was performed by passing structurally different inputs through the trained model — Gaussian noise, blank zero images, uniform white images, and real MRI samples. All inputs produced near-identical confidence scores, which was traced to the AdaptiveAvgPool2d layer in the original deeper model collapsing the entire spatial feature map into a single value per channel before classification. This means the model responds to global channel statistics rather than spatial structure. Despite this, the model achieved 89.7% validation accuracy on the full dataset, suggesting that global intensity and texture statistics are sufficiently discriminative for this dataset. Spatially-aware pooling or attention mechanisms would be a natural improvement.

A secondary benign/malignant classification layer was added on top of the primary four-class output by mapping predicted classes to clinical categories — Glioma as Malignant, Meningioma and Pituitary as Benign, and No Tumor as neither. The model showed a conservative bias toward benign predictions, which in a clinical screening context is preferable to over-predicting malignancy. However this was only done in the ipynb file, as I had difficulties transferring the model into the format provided from the jupyter notebook as github wouldn't let me upload the weights over 25mb which was the case with my previous more elaborate model. I have attached that along with the link to the repository in the classroom for your reference. I have also included the segmentation part of my project (as committed earlier) in the jupyter notebook, along with various evaluation metrics.

A volumetric proxy estimation was implemented to approximate tumor size from the predicted 2D bounding box using an ellipsoid volume formula. This was motivated by the clinical observation that volumetric analysis coupled with classification can support automated triage for surgery scheduling and treatment planning. Absolute volume estimates were inflated due to bounding box scale assumptions inherent to the single-plane approach, but relative ordering between classes was consistent with clinical expectations. Again, this is only present in the jupyter notebook and not in the file in the github repository.


# Limitations

The simplified model in this repository was reduced purely due to GitHub file size constraints and is not the model used for the reported results. The AdaptiveAvgPool2d layer in the original model discards spatial information, making it input-insensitive despite high accuracy. The No Tumor class was not well represented in the validation split. Volumetric estimates are approximations based on single-plane 2D bounding boxes and should not be interpreted as true volumetric measurements.
