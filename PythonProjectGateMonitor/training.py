# This program demonstrates a basic training loop for a Convolutional Neural Network (CNN)
# to perform binary image classification (e.g., gate is "open" or "closed").

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data
import torchvision
import torchvision.transforms as transforms
from dotenv import load_dotenv
load_dotenv()
import os

# 1. Define a simple Convolutional Neural Network (CNN) for image classification.
# CNNs are designed to process pixel data and are the standard for image tasks.
# We'll use a simple architecture to demonstrate the core concepts.
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # Convolutional layers to extract features from images.
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)  # 3 input channels (RGB), 16 output channels
        self.pool = nn.MaxPool2d(2, 2)               # Max pooling to downsample
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        
        # Fully connected layers for classification.
        self.fc1 = nn.Linear(32 * 8 * 8, 128)  # Adjust size based on input image size
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = torch.flatten(x, 1)  # Flatten all dimensions except the batch dimension
        x = self.relu(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x

# Define transformations to apply to each image.
transform = transforms.Compose([
    transforms.Resize((32, 32)),  # Resize all images to a consistent size
    transforms.ToTensor()         # Convert image to a PyTorch tensor
])

# Specify the path to your dataset.
#dataset_path = 'your_dataset_folder' # Replace with the actual path to your images

#Folder_structure must be this way:
#dataset
#--closed
#----images
#--open
#----images

dataset_path = os.environ["DATASET_PATH"]
if not os.path.exists(dataset_path):
    print(f"Error: Dataset folder '{dataset_path}' not found.")
    print("Please create the folder and add your 'open' and 'closed' subfolders with images.")
    exit()

# Load the dataset using ImageFolder.
try:
    dataset = torchvision.datasets.ImageFolder(root=dataset_path, transform=transform)
    # Create a DataLoader to iterate through the data in batches.
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)
    print(f"Found {len(dataset)} images in the dataset.")
except RuntimeError as e:
    print(f"Error: Could not load dataset. Make sure your folder structure is correct.")
    print(f"Details: {e}")
    exit()

# Instantiate the model, loss function, and optimizer.
model = SimpleCNN()
criterion = nn.BCELoss()  # Binary Cross-Entropy Loss for binary classification
optimizer = optim.Adam(model.parameters(), lr=0.001)

# The Training Loop.
num_epochs = 10
print("Starting training...")
for epoch in range(num_epochs):
    running_loss = 0.0
    for i, data in enumerate(dataloader, 0):
        inputs, labels = data
        
        # The labels from ImageFolder are integers (0 or 1),
        # so we need to convert them to float and add a dimension for BCELoss.
        labels = labels.float().unsqueeze(1)

        # Zero the parameter gradients.
        optimizer.zero_grad()
        
        # Forward pass, backward pass, and optimize.
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if i % 10 == 9:  # Print every 10 mini-batches
            print(f"Epoch: {epoch + 1}, Batch: {i + 1}, Loss: {running_loss / 10:.4f}")
            running_loss = 0.0

print("\nTraining complete.")

# Save the trained model.
model_save_path = "trained_gate_model.pth"
torch.save(model.state_dict(), model_save_path)
print(f"Model saved to '{model_save_path}'.")

# Verify the saved model by loading it back.
print("\nVerifying model by loading it back...")
loaded_model = SimpleCNN()
loaded_model.load_state_dict(torch.load(model_save_path))
loaded_model.eval() # Set model to evaluation mode
print("Model successfully loaded and ready for inference.")

print(dataset.class_to_idx)


