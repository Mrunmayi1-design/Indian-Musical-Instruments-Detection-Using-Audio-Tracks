import librosa

# Replace with the name of the audio file you copied
audio_file_path = r"C:\Users\MRUNMYI\.cache\kagglehub\datasets\aashidutt3\indian-music-instruments\versions\1\Flute\audio\allemande_fifth_fragment_preston.wav"

try:
    # Load the audio file
    y, sr = librosa.load(audio_file_path, sr=None)

    print(f"Audio loaded successfully from: {audio_file_path}")
    print(f"Sample Rate (sr): {sr} Hz")
    print(f"Number of audio samples: {len(y)}")
except Exception as e:
    print(f"An error occurred: {e}")