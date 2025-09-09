import librosa
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import load_model
import pandas as pd

# --- 1. Load the Trained Model ---
# Make sure the .h5 file is in the same directory as this script
model = load_model('indian_instrument_model.h5')
print("Model loaded successfully.")

# --- 2. Musical Note (Swara) Frequency Mapping ---
swara_frequencies = {
    'Sa': 261.63, 'Komal Re': 277.18, 'Re': 293.66,
    'Komal Ga': 311.13, 'Ga': 329.63, 'Ma': 349.23,
    'Tivra Ma': 369.99, 'Pa': 392.00, 'Komal Dha': 415.30,
    'Dha': 440.00, 'Komal Ni': 466.16, 'Ni': 493.88
}

# --- 3. Preprocessing Function ---
# --- Correct Preprocessing Function ---
# --- Correct Preprocessing Function ---
def preprocess_audio_segment(y, sr):
    """Converts a raw audio segment into a Mel-spectrogram with exactly 3 channels."""
    target_length_sec = 3
    target_samples = int(target_length_sec * sr)
    
    if len(y) > target_samples:
        y_padded = y[:target_samples]
    else:
        y_padded = librosa.util.pad_center(y, size=target_samples)

    mel_spec = librosa.feature.melspectrogram(y=y_padded, sr=sr, n_mels=128)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    # Ensure shape (128, 130, 1)
    mel_spec_db = np.expand_dims(mel_spec_db, axis=-1)

    # Explicitly keep only 3 channels (repeat exactly 3 times)
    mel_spec_db_rgb = np.repeat(mel_spec_db, 3, axis=-1)
    
    return mel_spec_db_rgb


# --- 4. Note Detection Function ---
def detect_swara(freq):
    """Detects the closest swara to a given fundamental frequency."""
    if np.isnan(freq) or freq < 70 or freq > 2000:
        return "N/A"
    
    min_diff = float('inf')
    closest_swara = "Unknown"
    
    for swara, swara_freq in swara_frequencies.items():
        diff = abs(np.log2(freq / swara_freq))
        if diff < min_diff:
            min_diff = diff
            closest_swara = swara
    
    if min_diff < 0.05:
        return closest_swara
    else:
        return "Unknown"

# --- 5. Main Analysis Pipeline ---
def analyze_audio_file(audio_path, window_size_sec=3, overlap_sec=1):
    y, sr = librosa.load(audio_path, sr=22050)
    
    # Get the class names from your model (adjust if your training order was different)
    class_labels = ['Flute', 'Mohanveena', 'Sitar', 'Tabla'] 
    
    results = []
    
    window_samples = int(window_size_sec * sr)
    overlap_samples = int(overlap_sec * sr)
    step_samples = window_samples - overlap_samples
    
    for i in range(0, len(y) - window_samples, step_samples):
        start_time = i / sr
        end_time = (i + window_samples) / sr
        
        segment = y[i:i + window_samples]
        mel_spec = preprocess_audio_segment(segment, sr)
        f0 = librosa.pyin(segment, fmin=70, fmax=2000, sr=sr)[0]
        
        prediction = model.predict(np.expand_dims(mel_spec, axis=0), verbose=0)
        predicted_class_index = np.argmax(prediction)
        predicted_instrument = class_labels[predicted_class_index]
        
        note = "N/A"
        if f0.size > 0 and not np.isnan(f0[0]):
            note = detect_swara(f0[0])

        results.append({
            'Time (s)': f"{start_time:.2f} - {end_time:.2f}",
            'Instrument': predicted_instrument,
            'Note': note
        })

    return pd.DataFrame(results)

# --- 6. Run the Analysis ---
if __name__ == "__main__":
    audio_file_to_analyze = r"C:\Users\MRUNMYI\.cache\kagglehub\datasets\aashidutt3\indian-music-instruments\versions\1\Flute\allemande_second_fragment_preston_resampled.wav" 
    
    if not os.path.exists(audio_file_to_analyze):
        print(f"Error: The audio file '{audio_file_to_analyze}' was not found.")
        print("Please place a .wav file in the new_audio_tracks folder and update the filename.")
    else:
        print("Starting analysis. This may take a few moments...")
        analysis_df = analyze_audio_file(audio_file_to_analyze)
        print("\nAnalysis Complete! Here are the results:")
        print(analysis_df)

        analysis_df.to_csv('analysis_results.csv', index=False)
        print("\nResults saved to analysis_results.csv")