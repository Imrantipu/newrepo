
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import NeuralNetwork
from train import train, test
from utils import get_device
from predict import predict_sample

device = get_device()
print(f"✅ Using {device}")

batch_size = 64
transform = transforms.ToTensor()

train_data = datasets.FashionMNIST("data", train=True, download=True, transform=transform)
test_data = datasets.FashionMNIST("data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=batch_size)
test_loader = DataLoader(test_data, batch_size=batch_size)

model = NeuralNetwork().to(device)
model = torch.compile(model)  # Optional if PyTorch ≥ 2.0
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

# Train with profiling
epochs = 5
for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}\n-------------------------------")
    train(train_loader, model, loss_fn, optimizer, device)
    test(test_loader, model, loss_fn, device)

torch.save(model.state_dict(), "model.pth")
model.load_state_dict(torch.load("model.pth"))
predict_sample(model, test_data, device)
