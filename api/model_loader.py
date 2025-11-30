import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import base64
import io

# Class labels for each crop
CLASS_LABELS = {
    "cotton": ['bacterial_blight', 'curl_virus', 'fussarium_wilt', 'healthy'],
    "maize": ['Blight', 'Common_Rust', 'Gray_Leaf_Spot', 'Healthy'],
    "rice": ['bacterial_leaf_blight', 'brown_spot', 'leaf_smut', 'healthy'], 
    "wheat": ['Brown_Rust', 'Healthy', 'Septoria', 'Stripe_Rust'],  
    "tomato": [
        'Bacterial_spot', 'Early_blight', 'Late_blight', 'Leaf_Mold',
        'Septoria_leaf_spot', 'Spider_mites Two-spotted_spider_mite',
        'Target_Spot', 'Tomato_Yellow_Leaf_Curl_Virus',
        'Tomato_mosaic_virus', 'healthy', 'powdery_mildew'
    ]
}

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def load_model(crop_name):
    """Load the correct model based on crop."""
    model_path = f"models/{crop_name}_resnet50.pth"
    num_classes = len(CLASS_LABELS[crop_name])

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()

    return model

def decode_image(base64_string):
    """Decode Base64 → PIL Image."""
    image_bytes = base64.b64decode(base64_string)
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return image

def predict(crop_name, base64_image):
    """Make prediction using correct crop model."""
    model = load_model(crop_name)
    image = decode_image(base64_image)
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, dim=1)

    label = CLASS_LABELS[crop_name][predicted_idx.item()]
    conf = float(confidence.item())

    return label, conf
