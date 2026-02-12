import os
import torch
import gdown
from PIL import Image
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from transformers import AutoImageProcessor, ViTForImageClassification
from werkzeug.utils import secure_filename

app = Flask(__name__, static_folder='static', template_folder='static')
CORS(app)

# Configuration
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
UPLOAD_FOLDER = 'uploads'
MODEL_FOLDER = 'models'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Global model variables
model = None
image_processor = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Google Drive model configuration
GOOGLE_DRIVE_FILE_ID = '1rZ94j8-kjbjWqGZ8JXAe_AWmdMNFPMfT'
MODEL_PATH = os.path.join(MODEL_FOLDER, 'vit_model.pth')
BASE_MODEL_NAME = "google/vit-base-patch16-224"

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def download_model_from_gdrive(file_id, output_path):
    """Download model from Google Drive"""
    try:
        print(f"Downloading model from Google Drive (File ID: {file_id})...")
        url = f'https://drive.google.com/uc?id={file_id}'
        gdown.download(url, output_path, quiet=False)
        print(f"Model downloaded successfully to {output_path}")
        return True
    except Exception as e:
        print(f"Error downloading model: {str(e)}")
        return False

def load_model():
    """Load the pretrained ViT model from Google Drive"""
    global model, image_processor
    try:
        # Download model if not already present
        if not os.path.exists(MODEL_PATH):
            print("Model not found locally. Downloading from Google Drive...")
            if not download_model_from_gdrive(GOOGLE_DRIVE_FILE_ID, MODEL_PATH):
                raise Exception("Failed to download model from Google Drive")
        
        print(f"Loading image processor from {BASE_MODEL_NAME}...")
        image_processor = AutoImageProcessor.from_pretrained(BASE_MODEL_NAME)
        
        print(f"Loading pretrained model from {MODEL_PATH}...")
        # Load the pretrained model state dict
        model_state = torch.load(MODEL_PATH, map_location=device)
        
        # Initialize model with base configuration
        model = ViTForImageClassification.from_pretrained(BASE_MODEL_NAME)
        
        # Load the pretrained weights
        model.load_state_dict(model_state)
        model.to(device)
        model.eval()
        
        print(f"Model loaded successfully on device: {device}")
        return True
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return False

def classify_image(image_path):
    """Run image classification using pretrained ViT model"""
    try:
        # Open and process image
        image = Image.open(image_path).convert('RGB')
        
        # Process image using the image processor
        inputs = image_processor(images=image, return_tensors="pt").to(device)
        
        # Run inference
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
        
        # Get predictions
        predicted_class_idx = logits.argmax(-1).item()
        probabilities = torch.softmax(logits, dim=-1)
        confidence = probabilities.max().item()
        
        # Get label name
        label = model.config.id2label.get(predicted_class_idx, f"Class {predicted_class_idx}")
        
        return {
            'class_idx': predicted_class_idx,
            'label': label,
            'confidence': round(confidence * 100, 2)
        }
    except Exception as e:
        print(f"Error during classification: {str(e)}")
        return None

@app.route('/')
def index():
    """Serve the main webpage"""
    return render_template('index.html')

@app.route('/classify', methods=['POST'])
def classify():
    """Image classification endpoint"""
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Check if image is in request
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Allowed: ' + ', '.join(ALLOWED_EXTENSIONS)}), 400
        
        # Save the uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Classify the image
        result = classify_image(filepath)
        if result is None:
            return jsonify({'error': 'Classification failed'}), 500
        
        # Clean up uploaded file
        os.remove(filepath)
        
        return jsonify({
            'success': True,
            'result': result,
            'message': 'Image classified successfully'
        }), 200
    
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(device),
        'model_type': 'ViT-Base-Patch16-224 (Pretrained)',
        'model_location': 'Google Drive'
    }), 200

if __name__ == "__main__":
    # Load model on startup
    if not load_model():
        print("⚠️ Warning: Model failed to load. API will return errors for classification requests.")
    else:
        print("✓ Model loaded successfully. Ready to classify images!")
    
    # Cloud Run expects the app to listen on PORT
    port = int(os.environ.get("PORT", 8080))
    app.run(host='0.0.0.0', port=port, debug=False)
