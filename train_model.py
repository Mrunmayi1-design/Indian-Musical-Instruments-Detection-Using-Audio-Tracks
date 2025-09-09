import librosa
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Flatten, Dense, Dropout, Input, Concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import VGG16
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Function for data augmentation
def augment_audio(y, sr):
    """Applies a random audio augmentation technique."""
    choice = np.random.randint(0, 3)
    if choice == 0:
        y_aug = librosa.effects.time_stretch(y, rate=np.random.uniform(0.8, 1.2))
    elif choice == 1:
        y_aug = librosa.effects.pitch_shift(y, sr=sr, n_steps=np.random.uniform(-3, 3))
    else:
        noise = np.random.uniform(-0.005, 0.005, len(y))
        y_aug = y + noise
    return y_aug

# --- Configuration ---
dataset_path = r"C:\Users\MRUNMYI\.cache\kagglehub\datasets\aashidutt3\indian-music-instruments\versions\1"
target_length_sec = 3
target_sr = 22050
target_samples = target_length_sec * target_sr
num_augmentations = 2

# --- Data & Label Lists ---
mel_spectrograms = []
labels = []
label_map = {}

# --- Preprocessing Loop ---
instrument_folders = os.listdir(dataset_path)

for instrument_name in instrument_folders:
    instrument_path = os.path.join(dataset_path, instrument_name)

    if not os.path.isdir(instrument_path):
        continue

    if instrument_name not in label_map:
        label_map[instrument_name] = len(label_map)
    current_label = label_map[instrument_name]

    audio_files = os.listdir(instrument_path)
    for audio_file in audio_files:
        audio_path = os.path.join(instrument_path, audio_file)
        
        if not audio_file.endswith('.wav'):
            print(f"Skipping non-WAV file: {audio_path}")
            continue
            
        if not os.path.isfile(audio_path):
            print(f"Skipping directory: {audio_path}")
            continue

        y, sr = librosa.load(audio_path, sr=target_sr, mono=True)
        
        signals_to_process = [y]
        for _ in range(num_augmentations):
            y_augmented = augment_audio(y, sr)
            signals_to_process.append(y_augmented)

        for signal in signals_to_process:
            if len(signal) > target_samples:
                y_padded = signal[:target_samples]
            else:
                y_padded = librosa.util.pad_center(signal, size=target_samples)

            mel_spec = librosa.feature.melspectrogram(y=y_padded, sr=target_sr, n_mels=128)
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

            mel_spectrograms.append(mel_spec_db)
            labels.append(current_label)

X = np.array(mel_spectrograms)
y = np.array(labels)
print("Preprocessing Complete!")
print(f"Total samples (original + augmented): {len(X)}")
print(f"Shape of a single spectrogram: {X[0].shape}")
print(f"Label mapping: {label_map}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Data Splitting Complete!")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

X_train = np.expand_dims(X_train, axis=-1)
X_test = np.expand_dims(X_test, axis=-1)

num_classes = len(label_map)
y_train_encoded = to_categorical(y_train, num_classes=num_classes)
y_test_encoded = to_categorical(y_test, num_classes=num_classes)

input_shape = (mel_spectrograms[0].shape[0], mel_spectrograms[0].shape[1], 1)
input_tensor = Input(shape=input_shape)
x = Concatenate()([input_tensor, input_tensor, input_tensor])
base_model = VGG16(weights='imagenet', include_top=False, input_tensor=x)

y_model = Flatten()(base_model.output)
y_model = Dense(256, activation='relu')(y_model)
y_model = Dropout(0.5)(y_model)
predictions = Dense(num_classes, activation='softmax')(y_model)

model = Model(inputs=base_model.input, outputs=predictions)

for layer in base_model.layers:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print(model.summary())

model.fit(
    X_train,
    y_train_encoded,
    epochs=20,
    batch_size=32,
    validation_split=0.1
)

loss, accuracy = model.evaluate(X_test, y_test_encoded, verbose=0)
print(f"Test Accuracy: {accuracy * 100:.2f}%")

y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

# Display unique labels in test and predicted
print("Unique test labels:", np.unique(y_test))
print("Unique predicted labels:", np.unique(y_pred))

conf_matrix = confusion_matrix(y_test, y_pred)
class_labels = list(label_map.keys())

plt.figure(figsize=(10, 8))
sns.heatmap(
    conf_matrix, annot=True, fmt='d', cmap='Blues',
    xticklabels=class_labels, yticklabels=class_labels
)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

print(classification_report(
    y_test,
    y_pred,
    labels=list(range(num_classes)),
    target_names=class_labels
))

model.save('indian_instrument_model.h5')
print("Model saved successfully!")
