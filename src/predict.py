import torch
import torchvision.transforms as transforms
from torchvision import models
import numpy as np
import pandas as pd
from PIL import Image
import os

class Predictor:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.model.eval()

    def preprocess_image(self, image_path):
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        image = Image.open(image_path).convert('RGB')
        return transform(image).unsqueeze(0)

    def predict(self, image_path):
        image_tensor = self.preprocess_image(image_path).to(self.device)
        with torch.no_grad():
            output = self.model(image_tensor)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            return probabilities.cpu().numpy()

    def load_model(self, model_path):
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))

def main(image_path, model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ...  # Load your hybrid model here
    predictor = Predictor(model, device)
    predictor.load_model(model_path)
    probabilities = predictor.predict(image_path)
    print("Predicted probabilities:", probabilities)

if __name__ == "__main__":
    # Example usage
    main("path/to/image.jpg", "path/to/model.pth")