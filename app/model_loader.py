from tensorflow.keras.models import load_model

# Load trained CNN model
MODEL_PATH = "models/cnn_model.h5"
model = load_model(MODEL_PATH)

# Class labels (match your dataset order)
class_labels = ["First Degree Burn", "Second Degree Burn", "Third Degree Burn"]

def predict_burn(img_array):
    # img_array should already be resized (224x224) and normalized
    prediction = model.predict(img_array)
    class_index = prediction.argmax(axis=1)[0]
    confidence = round(100 * prediction.max(), 2)
    return class_labels[class_index], confidence
