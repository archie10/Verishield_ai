import json
import os
import traceback
import torch
import gdown
from PIL import Image
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from torchvision import transforms
from transformers import AutoConfig, ViTForImageClassification

app = Flask(__name__, static_folder='static', template_folder='static')
allowed_origins_env = os.environ.get('ALLOWED_ORIGINS', '*').strip()
cors_origins = '*' if allowed_origins_env == '*' else [o.strip() for o in allowed_origins_env.split(',') if o.strip()]
CORS(app, origins=cors_origins)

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
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Match the exact validation preprocessing used in SportsImageClassification.ipynb
image_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.490, 0.449, 0.411], [0.231, 0.221, 0.230]),
])

# Google Drive model configuration
GOOGLE_DRIVE_FILE_ID = os.environ.get('GOOGLE_DRIVE_FILE_ID', '1rZ94j8-kjbjWqGZ8JXAe_AWmdMNFPMfT')
MODEL_PATH = os.environ.get('MODEL_PATH', os.path.join(MODEL_FOLDER, 'vit_model.pth'))
LABELS_PATH = os.environ.get('LABELS_PATH', os.path.join(MODEL_FOLDER, 'labels.json'))
BASE_MODEL_NAME = os.environ.get('BASE_MODEL_NAME', 'google/vit-base-patch16-224')


def load_label_map(num_labels):
    """Load optional class labels from models/labels.json or fall back to Class 0..N-1."""
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, 'r', encoding='utf-8') as f:
            raw = json.load(f)
        if isinstance(raw, list) and len(raw) == num_labels:
            return {i: str(name) for i, name in enumerate(raw)}
        if isinstance(raw, dict):
            return {int(k): str(v) for k, v in raw.items()}
    return {i: f"Class {i}" for i in range(num_labels)}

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
    global model
    try:
        # Download model if not already present
        if not os.path.exists(MODEL_PATH):
            print("Model not found locally. Downloading from Google Drive...")
            if not download_model_from_gdrive(GOOGLE_DRIVE_FILE_ID, MODEL_PATH):
                raise Exception("Failed to download model from Google Drive")
        
        print(f"Loading pretrained model from {MODEL_PATH}...")
        # Load the fine-tuned state dict onto CPU first
        model_state = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)

        # Infer class count from the checkpoint classifier head
        num_labels = model_state['classifier.weight'].shape[0]
        id2label = load_label_map(num_labels)
        label2id = {v: k for k, v in id2label.items()}

        try:
            config = AutoConfig.from_pretrained(BASE_MODEL_NAME, local_files_only=True)
        except Exception:
            config = AutoConfig.from_pretrained(BASE_MODEL_NAME)
        config.id2label = id2label
        config.label2id = label2id

        # Use from_pretrained(..., state_dict=...) so Transformers handles v4/v5 ViT key names
        model = ViTForImageClassification.from_pretrained(
            None,
            config=config,
            state_dict=model_state,
        )
        model.to(device)
        model.eval()
        
        print(f"Model loaded successfully ({num_labels} classes) on device: {device}")
        return True
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return False

def classify_image(image_source):
    """Run image classification using pretrained ViT model"""
    try:
        # Open and process image (accepts a file path, file-like stream, or PIL Image)
        if isinstance(image_source, Image.Image):
            image = image_source.convert('RGB')
        else:
            image = Image.open(image_source).convert('RGB')
        
        # Process image with the exact validation transform from training
        pixel_values = image_transform(image).unsqueeze(0).to(device)
        
        # Run inference
        with torch.inference_mode():
            outputs = model(pixel_values=pixel_values)
            logits = outputs.logits
        
        # Get predictions
        probabilities = torch.softmax(logits, dim=-1).squeeze(0)
        k = min(5, probabilities.shape[0])
        top_probs, top_indices = torch.topk(probabilities, k=k)
        predicted_class_idx = top_indices[0].item()
        confidence = top_probs[0].item()
        
        # Get label name
        label = model.config.id2label.get(predicted_class_idx, f"Class {predicted_class_idx}")
        top_predictions = [
            {
                'class_idx': idx.item(),
                'label': model.config.id2label.get(idx.item(), f"Class {idx.item()}"),
                'confidence': round(prob.item() * 100, 2),
            }
            for prob, idx in zip(top_probs, top_indices)
        ]
        
        return {
            'class_idx': predicted_class_idx,
            'label': label,
            'confidence': round(confidence * 100, 2),
            'top_predictions': top_predictions,
        }
    except Exception as e:
        print(f"Error during classification: {str(e)}")
        traceback.print_exc()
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
        
        # Classify the uploaded image directly from memory (no temp files or filename races)
        result = classify_image(file.stream)
        if result is None:
            return jsonify({'error': 'Classification failed'}), 500
        
        return jsonify({
            'success': True,
            'result': result,
            'message': 'Image classified successfully'
        }), 200
    
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint (returns 503 until the model is ready)"""
    loaded = model is not None
    return jsonify({
        'status': 'healthy' if loaded else 'unhealthy',
        'model_loaded': loaded,
        'num_labels': model.config.num_labels if loaded else None,
        'device': str(device),
        'model_type': 'ViT-Base-Patch16-224 (Fine-tuned)',
        'model_location': MODEL_PATH if os.path.exists(MODEL_PATH) else 'Google Drive'
    }), 200 if loaded else 503


# Load model automatically on import inside each WSGI worker (avoid gunicorn --preload with CUDA)
if os.environ.get('SKIP_MODEL_LOAD', '0') != '1':
    if not load_model():
        print("⚠️ Warning: Model failed to load. API will return errors for classification requests.")
    else:
        print("✓ Model loaded successfully. Ready to classify images!")


if __name__ == "__main__":
    if model is None and os.environ.get('SKIP_MODEL_LOAD', '0') != '1':
        load_model()

    # Cloud Run expects the app to listen on PORT
    port = int(os.environ.get("PORT", 8080))
    app.run(host='0.0.0.0', port=port, debug=False)
