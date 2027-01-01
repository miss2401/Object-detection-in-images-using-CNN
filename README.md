# CIFAR-10 Image Classification with PyTorch CNN

A compact Convolutional Neural Network (CNN) built with PyTorch to classify **CIFAR-10** images into 10 classes: `plane`, `car`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, and `truck`.

## Dataset & Preprocessing

- **Dataset:** CIFAR-10 (`3×32×32` RGB images, downloaded to `./data` via `torchvision`)
- **Transforms:** `ToTensor()` and `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`
- **DataLoader:** `batch_size=32`, `shuffle=True`, `num_workers=2`
- **Seed:** `torch.manual_seed(1)`

## Model Architecture

- `Conv2d(3, 12, 5)` → ReLU → `MaxPool2d(2, 2)`
- `Conv2d(12, 24, 5)` → ReLU → `MaxPool2d(2, 2)`
- `Flatten`
- `Linear(24 * 5 * 5, 140)` → ReLU
- `Linear(140, 92)` → ReLU
- `Linear(92, 10)`

## Training & Results

- **Loss:** `CrossEntropyLoss`
- **Optimizer:** `SGD` (`lr=0.001`, `momentum=0.9`)
- **Epochs:** 30
- **Training Loss:** `2.1757` (epoch 0) → `0.4134` (epoch 29), plotted across epochs with `matplotlib`
- **Test Accuracy:** **68.54%**
- **Saved Weights:** `model.pth` (`state_dict`)

## Inference on Custom Images

Reloads `model.pth`, resizes `frog.jpg`, `horse.jpg`, and `ship.jpg` to `32×32`, applies the same normalization, and displays predicted vs. true labels side by side (green title when correct, red when incorrect).

## Requirements & Usage

- `torch`, `torchvision`, `numpy`, `matplotlib`
- Run the notebook cells sequentially in Google Colab or Jupyter. Place `frog.jpg`, `horse.jpg`, and `ship.jpg` in the working directory before running the final inference cell.
