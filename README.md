# Skin Disease Detection - Combined Dataset Project 
## License

All Rights Reserved © 2026 Yadnyesh Chiplunkar

This project combines the HAM10000 dataset (10,000+ images) with custom skin disease classes for comprehensive skin disease detection.

## Dataset Overview

**HAM10000 Classes (from HAM10000 dataset):**
- `akiec`: Actinic Keratoses and Intraepithelial Carcinoma (327 images)
- `bcc`: Basal Cell Carcinoma (514 images)
- `bkl`: Benign Keratosis (1,099 images)
- `df`: Dermatofibroma (115 images)
- `mel`: Melanoma (1,113 images)
- `nv`: Melanocytic Nevi (6,705 images)
- `vasc`: Vascular Lesions (142 images)

**Custom Classes:**
- `healthy`: Healthy skin (17 images)
- `lupus`: Lupus (11 images)
- `ringworm`: Ringworm (11 images)
- `scalp_infections`: Scalp Infections (15 images)

**Total: 11 classes with 10,023 training images**

## Project structure
```
skin_disease_project/
  train.py               # Training script with CNN model
  organize_ham10000.py   # Script to organize HAM10000 dataset
  app.py                 # Flask app to serve predictions
  templates/             # HTML templates (index + result)
  saved_model/           # Where trained model is saved
  dataset/               # Organized dataset
    train/               # Training images by class
    val/                 # Validation images by class
  requirements.txt
  README.md
```

## How to use

### 1. Setup Dataset (Already Done)
The HAM10000 images have been organized using `organize_ham10000.py`, which:
- Reads HAM10000 metadata
- Organizes images into proper class folders
- Combines with your custom skin disease images

### 2. Install dependencies (preferably in a virtualenv):
```bash
pip install -r requirements.txt
```

### 3. Train the model:
```bash
# Standard training with validation split
python train.py --data_dir dataset --epochs 50 --batch_size 16 --img_size 224 --model_dir saved_model

# Train on ALL data (train + val combined)
python train.py --data_dir dataset --epochs 50 --batch_size 16 --img_size 224 --model_dir saved_model --use_all_data
```

4. After training, run the Flask app:
```bash
python app.py
# or
flask run
```

5. Open http://localhost:5000 in your browser and upload an image to get a prediction.

## Notes
- Training may be slow on CPU. Use a GPU-enabled environment if available.
- If your zip already contains `train/` and `val/`, you can point `--data_dir` to the extracted folder root.
- The project saves the final model under `saved_model/final_saved_model`. The Flask app expects it there.

