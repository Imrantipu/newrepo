import torch
import matplotlib.pyplot as plt
from utils import classes

def predict_sample(model, test_data, device):
    model.eval()
    x, y = test_data[0][0], test_data[0][1]

    with torch.no_grad():
        x = x.to(device)
        pred = model(x.unsqueeze(0))
        predicted = classes[pred[0].argmax(0)]
        actual = classes[y]
        print(f'Predicted: "{predicted}", Actual: "{actual}"')

    plt.imshow(x.cpu().squeeze(), cmap="gray")
    plt.title(f"Predicted: {predicted}, Actual: {actual}")
    plt.axis("off")
    plt.show()
