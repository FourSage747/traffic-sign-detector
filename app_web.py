import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

IMG_HEIGHT = 32
IMG_WIDTH = 32

class_names = {
    0: 'Speed limit (20km/h)', 1: 'Speed limit (30km/h)', 2: 'Speed limit (50km/h)', 
    3: 'Speed limit (60km/h)', 4: 'Speed limit (70km/h)', 5: 'Speed limit (80km/h)', 
    6: 'End of speed limit (80km/h)', 7: 'Speed limit (100km/h)', 8: 'Speed limit (120km/h)', 
    9: 'No passing', 10: 'No passing for vehicles over 3.5 tons', 
    11: 'Right-of-way at the next intersection', 12: 'Priority road', 13: 'Yield', 
    14: 'Stop', 15: 'No vehicles', 16: 'Vehicles over 3.5 tons prohibited', 17: 'No entry', 
    18: 'General caution', 19: 'Dangerous curve to the left', 20: 'Dangerous curve to the right', 
    21: 'Double curve', 22: 'Bumpy road', 23: 'Slippery road', 
    24: 'Road narrows on the right', 25: 'Road work', 26: 'Traffic signals', 
    27: 'Pedestrians', 28: 'Children crossing', 29: 'Bicycles crossing', 
    30: 'Beware of ice/snow', 31: 'Wild animals crossing', 
    32: 'End of all speed and passing limits', 33: 'Turn right ahead', 
    34: 'Turn left ahead', 35: 'Ahead only', 36: 'Go straight or right', 
    37: 'Go straight or left', 38: 'Keep right', 39: 'Keep left', 
    40: 'Roundabout mandatory', 41: 'End of no passing', 
    42: 'End of no passing by vehicles over 3.5 tons'
}

@st.cache_resource
def load_model_cached():
    try:
        model = load_model('traffic_sign_classifier.keras')
        return model
    except Exception as e:
        st.error(f"Error loading model 'traffic_sign_classifier.keras': {e}")
        return None

def preprocess_image(image_pil):
    image_np = np.array(image_pil)
    
    if image_np.shape[2] == 3:
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    else:
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
        
    img_resized = cv2.resize(image_bgr, (IMG_HEIGHT, IMG_WIDTH))
    
    img_normalized = img_resized.astype('float32') / 255.0
    
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    return img_batch

model = load_model_cached()

st.title("🚦 Traffic Sign Recognition")
st.write("Upload an image of a traffic sign, and the neural network will try to classify it.")

uploaded_file = st.file_uploader(
    "Choose an image file...", 
    type=["jpg", "jpeg", "png"]
)

if model is None:
    st.stop()

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    
    st.image(image, caption="Your uploaded image", use_container_width=True)
    
    with st.spinner('Analyzing image...'):
        image_to_predict = preprocess_image(image)
        
        prediction = model.predict(image_to_predict)
        
        predicted_class_index = np.argmax(prediction, axis=1)[0]
        predicted_class_name = class_names.get(predicted_class_index, "Unknown Class")
        confidence = np.max(prediction) * 100
        
        st.success(f"**Result:** {predicted_class_name}")
        st.write(f"**Confidence:** {confidence:.2f}%")