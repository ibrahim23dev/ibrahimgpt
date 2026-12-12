
import platform
import torch
import numpy as np

print("=" * 45)
print("       IBRAHIMGPT ENVIRONMENT CHECK")
print("=" * 45)

# System information
print("\nSystem:", platform.system())
print("Architecture:", platform.machine())
print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)

# Check Apple Silicon GPU
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("\nApple GPU (MPS): Available")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("\nNVIDIA GPU: Available")
else:
    device = torch.device("cpu")
    print("\nGPU: Not available, using CPU")

# Test tensor operation
x = torch.rand(3, 3, device=device)
y = torch.rand(3, 3, device=device)

result = x + y

print("Selected device:", device)
print("\nTensor calculation:")
print(result)

print("\nNumPy version:", np.__version__)
print("\nEnvironment check completed!")
