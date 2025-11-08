import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

data_dir = 'E:/ImageDetector/Train' 

IMG_HEIGHT = 32
IMG_WIDTH = 32
NUM_CLASSES = 43

print("Починаємо завантаження та обробку даних...")

data = []
labels = []

for class_index in range(NUM_CLASSES):
    class_path = os.path.join(data_dir, str(class_index))
    
    for img_name in os.listdir(class_path):
        try:
            img_path = os.path.join(class_path, img_name)
            image = cv2.imread(img_path)
            
            image_resized = cv2.resize(image, (IMG_HEIGHT, IMG_WIDTH))
            
            data.append(image_resized)
            labels.append(class_index)
            
        except Exception as e:
            print(f"Помилка при завантаженні зображення {img_path}: {e}")

data = np.array(data)
labels = np.array(labels)

data = data.astype('float32') / 255.0

print(f"\nЗавантажено {len(data)} зображень.")
print(f"Форма масиву даних (data): {data.shape}")
print(f"Форма масиву міток (labels): {labels.shape}")

X_train, X_val, y_train, y_val = train_test_split(
    data, 
    labels, 
    test_size=0.2, 
    random_state=42,
    stratify=labels
)

y_train = to_categorical(y_train, NUM_CLASSES)
y_val = to_categorical(y_val, NUM_CLASSES)

print("\nДані успішно підготовлено та розділено.")
print(f"Розмір X_train: {X_train.shape}")
print(f"Розмір X_val: {X_val.shape}")
print(f"Розмір y_train: {y_train.shape}")
print(f"Розмір y_val: {y_val.shape}")

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

IMG_HEIGHT = 32
IMG_WIDTH = 32
NUM_CLASSES = 43

model = Sequential()

model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)))

model.add(MaxPooling2D((2, 2)))

model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))

model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))

model.add(Flatten())

model.add(Dense(128, activation='relu'))

model.add(Dropout(0.5))

model.add(Dense(NUM_CLASSES, activation='softmax'))

print("\n--- Архітектура моделі успішно створена ---")
model.summary()

print("\n--- Компіляція моделі... ---")
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

epochs = 20
batch_size = 64

print(f"--- Початок тренування ({epochs} епох)... ---")

history = model.fit(X_train, y_train,
                    batch_size=batch_size,
                    epochs=epochs,
                    validation_data=(X_val, y_val))

print("--- Тренування завершено! ---")

model.save('traffic_sign_classifier.keras')
print("\nМодель збережено у файл 'traffic_sign_classifier.keras'")

import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

print("\n--- Оцінка моделі на тестових даних ---")

test_csv_path = 'E:/ImageDetector/Test.csv'
test_data_dir = 'E:/ImageDetector'

try:
    test_df = pd.read_csv(test_csv_path)
except FileNotFoundError:
    print(f"Помилка: Не знайдено файл {test_csv_path}")
    exit()


X_test = []
y_test = []

for index, row in test_df.iterrows():
    try:
        img_path = os.path.join(test_data_dir, row['Path'])
        image = cv2.imread(img_path)
        image_resized = cv2.resize(image, (IMG_HEIGHT, IMG_WIDTH))
        
        X_test.append(image_resized)
        y_test.append(row['ClassId'])
    except Exception as e:
        print(f"Помилка завантаження тестового зображення {img_path}: {e}")

X_test = np.array(X_test)
y_test = np.array(y_test)
X_test = X_test.astype('float32') / 255.0

y_test_categorical = to_categorical(y_test, NUM_CLASSES)

print(f"Завантажено {len(X_test)} тестових зображень.")

test_loss, test_accuracy = model.evaluate(X_test, y_test_categorical)

print(f"\nВтрати на тестових даних: {test_loss:.4f}")
print(f"Точність на тестових даних: {test_accuracy * 100:.2f}%")


print("\n--- Побудова графіків навчання ---")

history_dict = history.history

acc = history_dict['accuracy']
val_acc = history_dict['val_accuracy']
loss = history_dict['loss']
val_loss = history_dict['val_loss']

epochs_range = range(1, epochs + 1)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, 'bo-', label='Точність (Тренування)')
plt.plot(epochs_range, val_acc, 'ro-', label='Точність (Валідація)')
plt.title('Точність тренування та валідації')
plt.xlabel('Епохи')
plt.ylabel('Точність')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, 'bo-', label='Втрати (Тренування)')
plt.plot(epochs_range, val_loss, 'ro-', label='Втрати (Валідація)')
plt.title('Втрати тренування та валідації')
plt.xlabel('Епохи')
plt.ylabel('Втрати')
plt.legend()

plt.savefig('training_history.png')
print("Графіки збережено у 'training_history.png'")

# plt.show()