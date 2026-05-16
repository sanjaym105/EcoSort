import tensorflow as tf
import numpy as np
import cv2

# Load model
model = tf.keras.models.load_model("final_trained_model.h5")

# Class names (MUST match training)
class_names = ['Hazardous', 'Recycleable', 'Reusable']

# Image path
img_path = r"C:/Users/Admin/OneDrive/Desktop/waste_project/ai-service/dataset2/Reusable/Image_175.png"   # change this

# Read image
img = cv2.imread(img_path)

if img is None:
    print("❌ Image not found. Check path!")
    exit()

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (160, 160))
img = img / 255.0
img = np.expand_dims(img, axis=0)

# Predict
pred = model.predict(img)[0]

# soften predictions
temperature = 0.3
pred = np.exp(pred / temperature) / np.sum(np.exp(pred / temperature))

# Results
top_indices = pred.argsort()[-3:][::-1]

print("\nTop Predictions:")
for i in top_indices:
    print(f"{class_names[i]} → {pred[i]:.2f}")

print("\nFinal Prediction:", class_names[np.argmax(pred)])