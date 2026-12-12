
import torch
import torch.nn as nn
import torch.optim as optim

# Reproducibility
torch.manual_seed(42)

# Select device
if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Training device:", device)


# 1. Create training dataset
X = torch.linspace(-10, 10, 200).reshape(-1, 1)

# Target relationship: y = 2x + 1
Y = 2 * X + 1

X = X.to(device)
Y = Y.to(device)


# 2. Define Neural Network
class IbrahimNeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)


# 3. Initialize model
model = IbrahimNeuralNetwork().to(device)

# 4. Loss function
criterion = nn.MSELoss()

# 5. Optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=0.01
)


# 6. Training loop
epochs = 1000

print("\nStarting IbrahimGPT first experiment...\n")

for epoch in range(epochs):

    # Forward pass
    predictions = model(X)

    # Calculate loss
    loss = criterion(predictions, Y)

    # Clear old gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update weights
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {loss.item():.6f}"
        )


# 7. Test the trained model
model.eval()

test_input = torch.tensor(
    [[5.0], [10.0], [20.0]],
    device=device
)

with torch.no_grad():
    output = model(test_input)

print("\nModel Predictions:")

for x, prediction in zip(test_input, output):
    print(
        f"Input: {x.item():.1f} "
        f"Prediction: {prediction.item():.4f}"
    )


# 8. Save model
torch.save(
    model.state_dict(),
    "checkpoints/first_model.pth"
)

print("\nModel saved successfully!")
print("IbrahimGPT first experiment completed.")
