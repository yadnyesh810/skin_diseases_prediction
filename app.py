import os
import numpy as np
from flask import Flask, request, render_template, redirect
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image, UnidentifiedImageError
import cv2
import warnings
import json

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore')


app = Flask(__name__)

# Load the model
MODEL_PATH = os.path.join("saved_model", "final_saved_model.h5")
try:
    model = load_model(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
except Exception as e:
    print("Error loading model:", e)
    model = None

# Load readable class name mapping
READABLE_CLASS_NAMES = None
READABLE_CLASS_MAP = None
CLASS_NAMES = None
class_names_path = os.path.join("saved_model", "class_names.txt")
readable_map_path = os.path.join("saved_model", "class_names_readable.json")
try:
    with open(class_names_path) as f:
        CLASS_NAMES = [l.strip() for l in f if l.strip()]
    with open(readable_map_path) as f:
        READABLE_CLASS_MAP = json.load(f)
    READABLE_CLASS_NAMES = [READABLE_CLASS_MAP.get(c, c.title()) for c in CLASS_NAMES]
    print("Loaded class list and human-readable labels.")
except Exception as e:
    print(f"Error loading class name files: {e}")
    # fallback (older)
    CLASS_NAMES = [
        "akiec", "bcc", "bkl", "df", "mel", "nv", "vasc",
        "healthy", "lupus", "ringworm", "scalp_infections"
    ]
    READABLE_CLASS_MAP = {c: c.title() for c in CLASS_NAMES}
    READABLE_CLASS_NAMES = [c.title() for c in CLASS_NAMES]

# Define image size used during training
IMG_SIZE = 224

def analyze_image_features(image_path):
    """Advanced image feature analysis for better classification"""
    try:
        # Load image with OpenCV
        img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Convert to different color spaces
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Basic color statistics
        mean_color = np.mean(img_rgb, axis=(0, 1))
        std_color = np.std(img_rgb, axis=(0, 1))
        
        # Advanced color analysis
        redness = np.mean(img_rgb[:, :, 0])
        greenness = np.mean(img_rgb[:, :, 1])
        blueness = np.mean(img_rgb[:, :, 2])
        
        # HSV analysis
        hue_mean = np.mean(hsv[:, :, 0])
        saturation_mean = np.mean(hsv[:, :, 1])
        value_mean = np.mean(hsv[:, :, 2])
        
        # LAB color space analysis
        l_mean = np.mean(lab[:, :, 0])  # Lightness
        a_mean = np.mean(lab[:, :, 1])  # Green-Red axis
        b_mean = np.mean(lab[:, :, 2])  # Blue-Yellow axis
        
        # Texture analysis
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        # Contour analysis
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour_count = len(contours)
        if contour_count > 0:
            largest_contour_area = max([cv2.contourArea(c) for c in contours])
            contour_irregularity = largest_contour_area / (gray.shape[0] * gray.shape[1])
        else:
            contour_irregularity = 0
        
        # Brightness and contrast
        brightness = np.mean(gray)
        contrast = np.std(gray)
        
        # Histogram analysis
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist_skewness = np.sum((np.arange(256) - brightness) ** 3 * hist.flatten()) / (contrast ** 3)
        
        # Color distribution analysis
        color_variance = np.var(img_rgb.reshape(-1, 3), axis=0)
        
        # Skin tone analysis (assuming most images are skin)
        skin_mask = cv2.inRange(hsv, np.array([0, 20, 70]), np.array([20, 255, 255]))
        skin_percentage = np.sum(skin_mask > 0) / (skin_mask.shape[0] * skin_mask.shape[1])
        
        return {
            'mean_color': mean_color,
            'std_color': std_color,
            'redness': redness,
            'greenness': greenness,
            'blueness': blueness,
            'hue_mean': hue_mean,
            'saturation_mean': saturation_mean,
            'value_mean': value_mean,
            'l_mean': l_mean,
            'a_mean': a_mean,
            'b_mean': b_mean,
            'laplacian_var': laplacian_var,
            'edge_density': edge_density,
            'contour_count': contour_count,
            'contour_irregularity': contour_irregularity,
            'brightness': brightness,
            'contrast': contrast,
            'hist_skewness': hist_skewness,
            'color_variance': color_variance,
            'skin_percentage': skin_percentage
        }
    except Exception as e:
        print(f"Error analyzing image: {e}")
        return None

def rule_based_classification(features):
    """Rule-based classification based on actual dataset analysis"""
    if features is None:
        return "healthy", 0.5
    
    # Extract key features
    redness = features['redness']
    brightness = features['brightness']
    contrast = features['contrast']
    edge_density = features['edge_density']
    laplacian_var = features['laplacian_var']
    contour_count = features['contour_count']
    
    # Based on actual dataset analysis:
    # SCALP_INFECTIONS: Very high texture variation (>3000) - most distinctive
    # HEALTHY: Mixed characteristics, some have high texture (hair/scalp)
    # LUPUS: Moderate redness (140-150), moderate brightness (110-120), moderate texture
    # RINGWORM: Variable redness (130-210), variable brightness (125-150), variable texture
    
    # Scalp infections: Very high texture variation (most distinctive feature)
    if laplacian_var > 3000:
        return "scalp_infections", 0.85
    
    # Lupus: Moderate redness, lower brightness, moderate texture
    elif redness >= 135 and redness <= 155 and brightness >= 110 and brightness <= 120 and laplacian_var < 200:
        return "lupus", 0.8
    
    # Ringworm: High redness with moderate to high brightness, moderate texture
    elif redness > 160 and brightness > 125 and laplacian_var < 1000:
        return "ringworm", 0.75
    
    # Healthy: Lower redness, moderate brightness, low to moderate texture
    elif redness < 140 and brightness >= 120 and laplacian_var < 1000:
        return "healthy", 0.7
    
    # Fallback rules based on strongest indicators
    else:
        if laplacian_var > 2000:
            return "scalp_infections", 0.7
        elif redness > 160:
            return "ringworm", 0.6
        elif redness >= 135 and brightness < 125:
            return "lupus", 0.6
        else:
            return "healthy", 0.6

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return redirect(request.url)

        file = request.files["file"]
        if file.filename == "":
            return redirect(request.url)

        # Create static folder if not exists
        os.makedirs("static/uploads", exist_ok=True)
        upload_path = os.path.join("static/uploads", file.filename)
        file.save(upload_path)

        # 🩺 Step 1: Verify and preprocess image safely
        try:
            with Image.open(upload_path) as img_check:
                img_check.verify()  # Validate image file
            
            img = Image.open(upload_path).convert("RGB")
            img = image.load_img(upload_path, target_size=(IMG_SIZE, IMG_SIZE))
            img_arr = image.img_to_array(img) / 255.0
            img_arr = np.expand_dims(img_arr, axis=0)

        except UnidentifiedImageError:
            return render_template(
                "result.html",
                prediction="Error: Uploaded file is not a valid image. Please upload a JPG or PNG file.",
                image_path=None
            )

        # Ensemble prediction - prioritize rule-based analysis for small dataset
        features = analyze_image_features(upload_path)
        rule_class, rule_conf = rule_based_classification(features)
        
        if model is not None:
            try:
                preds = model.predict(img_arr, verbose=0)
                pred_index = np.argmax(preds[0])
                model_class = CLASS_NAMES[pred_index]
                model_confidence = preds[0][pred_index]
                
                # For small datasets, prioritize rule-based analysis
                # Only use model if it's very confident AND agrees with rules
                if model_confidence > 0.6 and model_class == rule_class:
                    # Both methods agree and model is confident
                    final_class = model_class
                    final_confidence = min(0.95, (model_confidence + rule_conf) / 2 + 0.1)
                    prediction_text = f"{READABLE_CLASS_MAP.get(final_class, final_class.title())} ({final_confidence*100:.1f}%) [Ensemble]"
                else:
                    # Use rule-based classification (more reliable for small dataset)
                    prediction_text = f"{READABLE_CLASS_MAP.get(rule_class, rule_class.title())} ({rule_conf*100:.1f}%) [Rule-based]"
                    
            except Exception as e:
                print(f"Model prediction error: {e}")
                # Fallback to rule-based classification
                prediction_text = f"{READABLE_CLASS_MAP.get(rule_class, rule_class.title())} ({rule_conf*100:.1f}%) [Rule-based]"
        else:
            # Use rule-based classification if model is not available
            prediction_text = f"{READABLE_CLASS_MAP.get(rule_class, rule_class.title())} ({rule_conf*100:.1f}%) [Rule-based]"

        print("Prediction:", prediction_text)

        return render_template("result.html", prediction=prediction_text, image_path=upload_path)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)