# OASIS Hybrid Dementia Model

This project aims to build a hybrid model that combines ResNet50, DenseNet-121, and EfficientNetB0 architectures to classify dementia types using the OASIS 1 dataset. The dataset consists of four classes of dementia, and the goal is to leverage the strengths of each model to improve classification performance.

## Project Structure

- **data/**: Contains the dataset files.
  - **raw/**: Directory for raw OASIS 1 dataset files.
  - **processed/**: Directory for processed dataset files ready for training and evaluation.

- **notebooks/**: Contains Jupyter notebooks for exploratory data analysis, model training, and evaluation.
  - **Dementia_Pred.ipynb**: Notebook for data analysis and model evaluation.

- **src/**: Source code for the project.
  - **datasets.py**: Defines the dataset class for loading and preprocessing the OASIS 1 dataset.
  - **models/**: Contains model architecture implementations.
    - **resnet50.py**: Implementation of the ResNet50 model.
    - **densenet121.py**: Implementation of the DenseNet-121 model.
    - **efficientnet_b0.py**: Implementation of the EfficientNetB0 model.
    - **hybrid_model.py**: Combines outputs of ResNet50, DenseNet-121, and EfficientNetB0.
  - **train.py**: Contains the training loop for the hybrid model.
  - **evaluate.py**: Defines evaluation metrics and methods for model performance assessment.
  - **predict.py**: Handles prediction using the trained hybrid model on new data.
  - **utils.py**: Contains utility functions for data processing and model management.

- **configs/**: Configuration files for model training.
  - **default.yaml**: Stores hyperparameters and settings.

- **tests/**: Contains unit tests for the project.
  - **test_models.py**: Unit tests for model implementations.

- **requirements.txt**: Lists Python package dependencies required for the project.

- **environment.yml**: Used for creating a conda environment with specified dependencies.

- **.gitignore**: Specifies files and directories to be ignored by Git.

## Setup Instructions

1. Clone the repository:
   ```
   git clone <repository-url>
   cd oasis-hybrid-dementia
   ```

2. Install dependencies:
   - Using pip:
     ```
     pip install -r requirements.txt
     ```
   - Or using conda:
     ```
     conda env create -f environment.yml
     ```

3. Prepare the dataset:
   - Place the raw OASIS 1 dataset files in the `data/raw/` directory.
   - Run the preprocessing script to prepare the dataset for training.

4. Train the model:
   - Use the `train.py` script to start training the hybrid model.

5. Evaluate the model:
   - Use the `evaluate.py` script to assess the model's performance on the validation/test set.

6. Make predictions:
   - Use the `predict.py` script to make predictions on new data.

## Models

- **ResNet50**: A deep residual network that helps in training very deep networks by using skip connections.
- **DenseNet-121**: A densely connected convolutional network that improves the flow of information and gradients throughout the network.
- **EfficientNetB0**: A model that scales up the baseline network efficiently, achieving better accuracy with fewer parameters.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.