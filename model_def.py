"""
Model definition and loader for the PlantVillage CNN.

The model in `model.pkl` was saved with plain `pickle.dump(model)`, which stores
only the layer weights/structure of the custom `PlantCNN` class, not its source
code or `forward` method. To load it we must:
  1. Make a `PlantCNN` class (with the correct architecture + forward) importable
     as `__main__.PlantCNN`, which is the name pickle recorded.
  2. Remap CUDA-saved tensors onto the CPU.

The architecture below was recovered directly from the pickled weights:
    conv1: Conv2d(3,  16, 3, padding=1) + BatchNorm2d(16)
    conv2: Conv2d(16, 32, 3, padding=1) + BatchNorm2d(32)
    conv3: Conv2d(32, 64, 3, padding=1) + BatchNorm2d(64)
    fc1:   Linear(64*16*16=16384, 128) + Dropout(0.5)
    fc2:   Linear(128, 38)
A single MaxPool2d(2) is applied after each conv block, so a 128x128 input
collapses to 64x16x16 before the classifier (128 -> 64 -> 32 -> 16).
"""

import io
import pickle

import torch
import torch.nn as nn
import torch.nn.functional as F

# Input image size the network expects (square).
IMAGE_SIZE = 128

# The 38 PlantVillage classes, in the alphabetical order produced by
# torchvision.datasets.ImageFolder (the standard training setup).
CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]


class PlantCNN(nn.Module):
    """CNN architecture recovered from model.pkl."""

    def __init__(self, num_classes: int = 38):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.fc1 = nn.Linear(64 * 16 * 16, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # 128 -> 64
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # 64  -> 32
        x = self.pool(F.relu(self.bn3(self.conv3(x))))  # 32  -> 16
        x = torch.flatten(x, 1)                         # 64*16*16 = 16384
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class _CpuUnpickler(pickle.Unpickler):
    """Unpickler that forces CUDA-saved tensors onto the CPU."""

    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(
                io.BytesIO(b), map_location="cpu", weights_only=False
            )
        return super().find_class(module, name)


def load_model(path: str = "model.pkl") -> nn.Module:
    """Load the pickled PlantCNN model, mapping it to the CPU.

    The pickle references ``__main__.PlantCNN``; we register our reconstructed
    class there so unpickling rebuilds the model with a working ``forward``.
    """
    import __main__
    if not hasattr(__main__, "PlantCNN"):
        __main__.PlantCNN = PlantCNN

    with open(path, "rb") as f:
        model = _CpuUnpickler(f).load()

    model.eval()
    return model
