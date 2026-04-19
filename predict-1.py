import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import sys
import os

# 1. Define the exact same CNN Architecture
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, 1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(16, 32, 3, 1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        
        # In model-1.py: self.conv1 had padding=1, let's fix it to match perfectly
        # Wait, the exact architecture from model-1.py was:
        # conv1(in=3, out=16, k=3, padding=1)
        # pool1(k=2, stride=2)
        # conv2(in=16, out=32, k=3, padding=1)
        # pool2(k=2, stride=2)
        # linear(32*16*16, 128)
        # linear(128, 2)
        pass

# Let me redefine exactly as model-1.py
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.fc1 = nn.Linear(32 * 16 * 16, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, 2)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        
        x = x.view(x.size(0), -1)
        
        x = self.fc1(x)
        x = self.relu3(x)
        x = self.fc2(x)
        return x

def predict_image(image_path, model_path="model_1.pth"):
    # Check if files exist
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found!")
        return
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found!")
        return

    # Basic setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleCNN().to(device)
    
    # Check if CPU/GPU weights need mapping
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()  # Set model to evaluation mode

    # Define Image transformations (same as training)
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # Load and process image
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)  # Add batch dimension

    # Predict
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        
        # Get the predicted class
        _, predicted = torch.max(outputs.data, 1)
        prediction_index = predicted.item()

    # In our dataset folder structure: 'AI' was first inside 'data-1/train', 'Real' was second.
    # So index 0 = AI, index 1 = Real
    classes = ['AI Generated', 'Real Image']
    result = classes[prediction_index]
    confidence = probabilities[0][prediction_index].item() * 100

    print(f"\nImage: {image_path}")
    print(f"Prediction: {result} ({confidence:.2f}% confidence)")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        # User passed an image from command line
        predict_image(sys.argv[1])
    else:
        # Just run two automatic tests to show it works
        print("No image path provided via command line. Running automated tests...")
        
        ai_test = "data-1/test/AI/ai_test_1.png"
        real_test = "data-1/test/Real/real_test_1.png"
        
        print("\n--- Testing an AI Image ---")
        predict_image(ai_test)
        
        print("\n--- Testing a Real Image ---")
        predict_image(real_test)
        
        print("\n[Tip] You can run any image by using: python predict.py path/to/your/image.png")
