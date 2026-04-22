import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import os

# Load your model
model_path = r"C:\Users\Snehal\OneDrive\Documents\SkinBurn\cnn_model_vgg16.h5"
model = load_model(model_path)

# Classes (same as your dataset)
classes = ['1st_degree', '2nd_degree', '3rd_degree']

# Path to test image
img_path = r"C:\Users\Snehal\OneDrive\Documents\SkinBurn\dataset\test\2nd_degree\sample.jpg"

# Preprocess image
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
pred = model.predict(img_array)
pred_class = classes[np.argmax(pred)]
confidence = np.max(pred) * 100

print(f"Predicted Burn Level: {pred_class} ({confidence:.2f}% confidence)")
