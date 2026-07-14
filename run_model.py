# Run model.ipynb as script (same logic, executed in order)
import numpy as np
import cv2
import os
import random
import matplotlib.pyplot as plt
import pickle

# setting the path to our eye dataset:
Directory = r'D:\New folder\driver-drowsiness-detection-Project\dataset_new\train'
CATEGORIES = ['Closed', 'Open']

# MobileNetV2 requires 224x224 RGB images
img_size = 224
data = []

for category in CATEGORIES:
    folder = os.path.join(Directory, category)
    label = CATEGORIES.index(category)
    for img in os.listdir(folder):
        img_path = os.path.join(folder, img)
        img_arr = cv2.imread(img_path)
        img_arr = cv2.resize(img_arr, (img_size, img_size))
        img_arr = cv2.cvtColor(img_arr, cv2.COLOR_BGR2RGB)
        data.append([img_arr, label])

print("Loaded", len(data), "samples")

# shuffle
random.shuffle(data)

X = []
Y = []
for features, label in data:
    X.append(features)
    Y.append(label)

X = np.array(X)
Y = np.array(Y)

# Save
pickle.dump(X, open('X.pkl', 'wb'))
pickle.dump(Y, open('Y.pkl', 'wb'))

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
X = preprocess_input(X)

# importing required libraries for model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam

# Load MobileNetV2 base model
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze layers
for layer in base_model.layers:
    layer.trainable = False

# Add custom layers (like your Dense layers)
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
output = Dense(2, activation='softmax')(x)

# Create final model
model = Model(inputs=base_model.input, outputs=output)

# Compile model
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train model
print("Training...")
model.fit(X, Y, epochs=5, validation_split=0.1, batch_size=32)

loss, accuracy = model.evaluate(X, Y)
print("Final Model Accuracy:", accuracy * 100, "%")


model.save("custmodel.h5")
print("Saved custmodel.h5")
