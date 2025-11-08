import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

IMG_HEIGHT = 32
IMG_WIDTH = 32

try:
    model = load_model('traffic_sign_classifier.keras')
    print("--- Модель 'traffic_sign_classifier.keras' успішно завантажено ---")
except Exception as e:
    print(f"Помилка завантаження моделі: {e}")
    print("Переконайтеся, що файл 'traffic_sign_classifier.keras' знаходиться в тій же папці.")
    exit()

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

def preprocess_image(image_path):
    try:
        img = cv2.imread(image_path)
        if img is None:
            print(f"Помилка: Не вдалося прочитати зображення за шляхом: {image_path}")
            return None
        
        img_resized = cv2.resize(img, (IMG_HEIGHT, IMG_WIDTH))
        
        img_normalized = img_resized.astype('float32') / 255.0
        
        img_batch = np.expand_dims(img_normalized, axis=0)
        
        return img_batch
        
    except Exception as e:
        print(f"Помилка під час обробки зображення: {e}")
        return None

while True:
    try:
        path = input("\nВведіть шлях до зображення знаку (або 'q' для виходу): ")
        
        if path.lower() == 'q':
            break

        cleaned_path = path.strip(' "')
            
        image_to_predict = preprocess_image(path)
        
        if image_to_predict is not None:
            prediction = model.predict(image_to_predict)
            
            predicted_class_index = np.argmax(prediction, axis=1)[0]
            
            predicted_class_name = class_names.get(predicted_class_index, "Невідомий клас")
            
            confidence = np.max(prediction) * 100
            
            print("\n--- РЕЗУЛЬТАТ ---")
            print(f">>> Розпізнано: {predicted_class_name}")
            print(f">>> Впевненість: {confidence:.2f}%")
            
    except Exception as e:
        print(f"Сталася помилка: {e}")

print("--- Роботу завершено ---")