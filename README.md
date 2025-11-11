# ANN_Mini_Project_01

## Deep Neural Network from Scratch using NumPy

### Project Goal
This project aims to implement a 3-layer deep neural network entirely from scratch using NumPy for binary classification. The implementation covers synthetic dataset generation, core neural network components (activation functions, forward/backward propagation), parameter initialization, model training, and performance visualization.

### Dataset Description
A synthetic 2D dataset was created for this binary classification task. It consists of 200 samples with two distinct classes (0s and 1s). The dataset was generated using `sklearn.datasets.make_blobs` to ensure a clear separation between the two classes. The initial visualization, titled 'Synthetic Dataset for Binary Classification', clearly shows two well-separated clusters, indicating a classification problem that a neural network can learn effectively.

### Neural Network Implementation Details

#### Architecture
The neural network is designed with three layers:
*   **Input Layer**: 2 features (matching the 2D synthetic data).
*   **Hidden Layer 1**: 20 units.
*   **Hidden Layer 2**: 7 units.
*   **Output Layer**: 1 unit (for binary classification).

#### Activation Functions
*   **Hidden Layers**: ReLU (Rectified Linear Unit) activation function is used for both hidden layers to introduce non-linearity.
*   **Output Layer**: Sigmoid activation function is used for the output layer to produce probabilities between 0 and 1, suitable for binary classification.

#### Parameter Initialization
Weights for each layer were initialized with small random values to break symmetry and aid in learning (specifically, `np.random.randn(...) * 0.01`). Biases were initialized to zeros.

#### Core Functions
The implementation includes `sigmoid` and `relu` activations and their derivatives, along with modular `linear_forward`, `activation_forward`, `L_model_forward` for the forward pass, and `linear_backward`, `activation_backward`, `L_model_backward` for the backward pass, forming a complete deep learning framework.

### Training Process
The model was trained using the following specifications:
*   **Cost Function**: Binary cross-entropy was used to measure the difference between predicted probabilities and true labels.
*   **Optimization**: Gradient descent was employed to update the model's weights and biases.
*   **Learning Rate**: A learning rate of 0.01 was used to control the step size during parameter updates.
*   **Iterations**: The network was trained for 2500 iterations (epochs).
*   **Monitoring**: During training, both the cost and accuracy were calculated and recorded every 100 iterations to track the learning progress.

### Observed Training Results
The training process yielded positive results, as evidenced by the 'Training Cost' and 'Training Accuracy' plots:
*   **Training Cost**: The 'Training Cost' plot demonstrates a clear decreasing trend. The initial cost was approximately 0.693, which steadily reduced over iterations, indicating that the model was effectively learning to minimize the prediction error.
*   **Training Accuracy**: The 'Training Accuracy' plot shows a sharp increase. The model started with an accuracy around 50% (random guess for binary classification) and quickly converged to 100% accuracy, meaning it was able to perfectly classify all training examples. This suggests the network successfully learned the underlying patterns in the synthetic dataset.
