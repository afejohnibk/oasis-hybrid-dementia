import unittest
from src.models.resnet50 import ResNet50
from src.models.densenet121 import DenseNet121
from src.models.efficientnet_b0 import EfficientNetB0
from src.models.hybrid_model import HybridModel

class TestModels(unittest.TestCase):

    def setUp(self):
        self.resnet_model = ResNet50()
        self.densenet_model = DenseNet121()
        self.efficientnet_model = EfficientNetB0()
        self.hybrid_model = HybridModel()

    def test_resnet_output_shape(self):
        input_tensor = torch.randn(1, 3, 224, 224)
        output = self.resnet_model(input_tensor)
        self.assertEqual(output.shape, (1, 4))  # Assuming 4 classes

    def test_densenet_output_shape(self):
        input_tensor = torch.randn(1, 3, 224, 224)
        output = self.densenet_model(input_tensor)
        self.assertEqual(output.shape, (1, 4))  # Assuming 4 classes

    def test_efficientnet_output_shape(self):
        input_tensor = torch.randn(1, 3, 224, 224)
        output = self.efficientnet_model(input_tensor)
        self.assertEqual(output.shape, (1, 4))  # Assuming 4 classes

    def test_hybrid_model_output_shape(self):
        input_tensor = torch.randn(1, 3, 224, 224)
        output = self.hybrid_model(input_tensor)
        self.assertEqual(output.shape, (1, 4))  # Assuming 4 classes

if __name__ == '__main__':
    unittest.main()