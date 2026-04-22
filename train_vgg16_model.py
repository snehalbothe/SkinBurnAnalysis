import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# === Path to your dataset ===
base_dir = r"C:\Users\Snehal\OneDrive\Documents\SkinBurn\dataset"

# === Data Generators ===
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    os.path.join(base_dir, "train"),
    target_size=(224, 224),
    batch_size=16,
    class_mode='categorical'
)

val_data = val_datagen.flow_from_directory(
    os.path.join(base_dir, "valid"),
    target_size=(224, 224),
    batch_size=16,
    class_mode='categorical'
)

test_data = test_datagen.flow_from_directory(
    os.path.join(base_dir, "test"),
    target_size=(224, 224),
    batch_size=16,
    class_mode='categorical'
)

# === Load Pretrained VGG16 Model ===
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False  # freeze layers

# === Build Model ===
model = Sequential([
    base_model,
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(3, activation='softmax')  # 3 output classes
])

model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# === Callbacks ===
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
checkpoint = ModelCheckpoint("cnn_model_vgg16.h5", monitor='val_accuracy', save_best_only=True)

# === Train the Model ===
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=25,
    callbacks=[early_stop, checkpoint]
)

# === Evaluate ===
val_loss, val_acc = model.evaluate(val_data)
print(f"\n✅ Validation Accuracy: {val_acc * 100:.2f}%")

# === Test Performance ===
test_loss, test_acc = model.evaluate(test_data)
print(f"🧪 Test Accuracy: {test_acc * 100:.2f}%")

# === Confusion Matrix ===
Y_pred = model.predict(test_data)
y_pred = np.argmax(Y_pred, axis=1)
print("\nConfusion Matrix:")
print(confusion_matrix(test_data.classes, y_pred))
print("\nClassification Report:")
print(classification_report(test_data.classes, y_pred, target_names=test_data.class_indices.keys()))

# === Plot Training Graphs ===
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.legend()
plt.show()
