import torch

def get_device():
    return (
        torch.device(torch.accelerator.current_accelerator().type)
        if torch.accelerator.is_available()
        else torch.device("cpu")
    )

classes = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]
