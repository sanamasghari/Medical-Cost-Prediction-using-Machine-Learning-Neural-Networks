# Medical Cost Prediction using Regression and Neural Networks
## Project Overview

The goal of this project is to predict annual medical insurance costs based on patient attributes such as age, Body Mass Index (BMI), number of children, smoking status, sex, and region. The relationship between input features and the target variable is highly non-linear, making it a suitable problem for both classical regression and deep learning approaches.

## Objective

* Predict individual medical costs using machine learning and deep learning models.
* Compare the performance of Linear Regression and Neural Networks.
* Analyze the impact of non-linear modeling on prediction accuracy.

## Data Preprocessing
* Categorical features such as sex, smoker, and region were converted into numerical format using One-Hot Encoding.
* Continuous features like age and bmi were standardized to improve model convergence and training stability.
* The processed data was converted into PyTorch tensors (FloatTensor) for neural network training.

## Models

### 1. Linear Regression (Baseline)

Implemented using Scikit-Learn
Trained as a baseline model
Evaluated using Mean Squared Error (MSE) on the test set

### 2. Neural Network Model

Fully connected feedforward neural network built using nn.Sequential
Architecture:
Input layer matching feature size
Two hidden layers (64 neurons each) with ReLU activation
Output layer with 1 neuron for regression prediction
Loss function: Mean Squared Error Loss (MSELoss)
Optimizer: Adam (learning rate = 0.01)
Training epochs: 100
Results and Comparison

The neural network model was trained and compared against linear regression using test MSE. The comparison shows how model complexity affects performance on non-linear data.

## Technologies
* Python
* PyTorch
* Scikit-Learn
* Pandas
* NumPy
* Matplotlib

## Key Insight

The use of the ReLU activation function allows the neural network to learn non-linear patterns in the data, which linear regression cannot capture. This makes neural networks more suitable for problems where feature relationships are complex and not linearly separable.