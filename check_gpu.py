import torch

print("PyTorch Version:", torch.__version__)

if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Apple GPU Available:", True)
else:
    device = torch.device("cpu")
    print("Apple GPU Available:", False)

x = torch.rand(3, 3, device=device)

print("Device:", x.device)
print("Tensor:", x)