import torch
from torch.profiler import profile, record_function, ProfilerActivity, schedule, tensorboard_trace_handler

def train(dataloader, model, loss_fn, optimizer, device):
    size = len(dataloader.dataset)
    model.train()

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=schedule(wait=1, warmup=1, active=3, repeat=1),
        on_trace_ready=tensorboard_trace_handler("log/profiler"),
        record_shapes=True,
        profile_memory=True,
        with_stack=True
    ) as prof:

        for batch, (X, y) in enumerate(dataloader):
            X, y = X.to(device), y.to(device)

            with record_function("forward"):
                pred = model(X)
                loss = loss_fn(pred, y)

            with record_function("backward"):
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

            if batch % 100 == 0:
                print(f"loss: {loss.item():>7f}  [{(batch+1)*len(X):>5d}/{size:>5d}]")

            prof.step()

def test(dataloader, model, loss_fn, device):
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss = 0
    correct = 0

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    test_loss /= num_batches
    accuracy = 100 * correct / size
    print(f"Test Error: Accuracy: {accuracy:.1f}%, Avg loss: {test_loss:.4f}")
