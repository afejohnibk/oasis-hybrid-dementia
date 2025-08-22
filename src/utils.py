import os
import torch

def save_model(model, filepath):
    torch.save(model.state_dict(), filepath)

def load_model(model, filepath):
    model.load_state_dict(torch.load(filepath))
    return model

def create_directory(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")