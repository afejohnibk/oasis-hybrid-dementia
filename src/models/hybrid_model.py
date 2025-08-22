import torch
import torch.nn as nn
from torchvision import models

class HybridModel(nn.Module):
    def __init__(self, num_classes):
        super(HybridModel, self).__init__()
        
        # Load pre-trained models
        self.resnet50 = models.resnet50(pretrained=True)
        self.densenet121 = models.densenet121(pretrained=True)
        self.efficientnet_b0 = models.efficientnet_b0(pretrained=True)
        
        # Modify the final layers to match the number of classes
        self.resnet50.fc = nn.Linear(self.resnet50.fc.in_features, num_classes)
        self.densenet121.classifier = nn.Linear(self.densenet121.classifier.in_features, num_classes)
        self.efficientnet_b0.classifier = nn.Linear(self.efficientnet_b0.classifier.in_features, num_classes)
        
        # Define a fully connected layer to combine outputs
        self.fc = nn.Linear(num_classes * 3, num_classes)

    def forward(self, x):
        # Get outputs from each model
        resnet_out = self.resnet50(x)
        densenet_out = self.densenet121(x)
        efficientnet_out = self.efficientnet_b0(x)
        
        # Concatenate outputs
        combined = torch.cat((resnet_out, densenet_out, efficientnet_out), dim=1)
        
        # Final output
        output = self.fc(combined)
        return output