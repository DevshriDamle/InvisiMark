import numpy as np
import tensorflow as tf
import tensorflow_addons as tfa
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array


# Load model once globally
# Fix: load model with custom loss
model = load_model('model/cnn_model.h5', custom_objects={
    'SigmoidFocalCrossEntropy': tfa.losses.SigmoidFocalCrossEntropy
})

CLASS_NAMES = ['Benign', 'Malignant']

def predict_skin_cancer(image_path):
    img = load_img(image_path, target_size=(224, 224))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]
    label = CLASS_NAMES[1] if prediction > 0.5 else CLASS_NAMES[0]
    confidence = float(prediction) if prediction > 0.5 else 1 - float(prediction)
    confidence = round(confidence * 100, 2)

    return label, confidence
