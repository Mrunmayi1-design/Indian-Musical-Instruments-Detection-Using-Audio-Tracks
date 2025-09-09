import kagglehub

# This will download the dataset to your local machine.
# Make sure you have your Kaggle API credentials set up.
path = kagglehub.dataset_download("aashidutt3/indian-music-instruments")

print("Dataset downloaded to:", path)
