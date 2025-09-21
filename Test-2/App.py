import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import numpy as np
import os

# --- 1. Define the Neural Network Model (Must be identical to the trained model) ---
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(28*28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        # Flatten the input tensor from (batch_size, 1, 28, 28) to (batch_size, 784)
        x = x.view(-1, 28*28)
        # Apply the layers with ReLU activation
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# --- 2. Load the Pre-trained Model ---
@st.cache_resource # Cache the model loading to prevent reloading on every rerun
def load_model():
    model = SimpleNN()
    # Define the path to your saved model (adjust if your path is different)

    model_path = "Model/mnist_model.pth"
    # Check if model exists
    if not os.path.exists(model_path):
        st.error(f"Error: Model not found at '{model_path}'. Please ensure the model is saved correctly.")
        st.stop() # Stop the app if model is not found
    
    model.load_state_dict(torch.load(model_path))
    model.eval() # Set the model to evaluation mode
    return model

model = load_model()

# --- 3. Define Image Transformations ---
# These must be the same as used during training for consistency
image_transform = transforms.Compose([
    transforms.Resize((28, 28)),          # Resize image to 28x28 pixels
    transforms.Grayscale(num_output_channels=1), # Ensure it's a single-channel grayscale image
    transforms.ToTensor(),                # Convert image to PyTorch tensor (scales to [0, 1])
    transforms.Normalize((0.5,), (0.5,))  # Normalize pixel values to [-1, 1]
])

# --- 4. Prediction Function ---
def predict_image(image_pil, model):
    # Apply transformations to the PIL Image
    image_tensor = image_transform(image_pil).unsqueeze(0) # Add a batch dimension

    # Make a prediction with the model
    with torch.no_grad(): # Disable gradient calculations for inference
        output = model(image_tensor)
    
    # Get the predicted class (digit)
    _, predicted_class = torch.max(output.data, 1)
    return predicted_class.item()

# --- 5. Streamlit App Layout ---
st.title("MNIST Digit Predictor")
st.write("Upload a handwritten digit image, and I'll predict what it is!")

uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Read the image
    image = Image.open(uploaded_file)
    
    # Display the uploaded image
    st.image(image, caption='Uploaded Image', use_column_width=True)
    st.write("")
    st.write("Predicting...")
    
    # Make prediction
    prediction = predict_image(image, model)
    
    st.success(f"The model predicts this is a: **{prediction}**")

else:
    st.info("Please upload an image file.")

st.markdown(
    """
    ---
    **How to use:**
    1. Make sure you have a `models` folder in the same directory as this script.
    2. Place your `mnist_model.pth` file inside the `models` folder.
    3. Upload a handwritten digit image (28x28 pixels or larger; it will be resized).
    """
)
