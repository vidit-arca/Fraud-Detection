import os
import torch
from torchvision import transforms
from PIL import Image
from model import ForgeryClassifier
from pdf2image import convert_from_path

# Device selection
if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    ),
])

def predict_image(image_path, model_path, device=device, label_map={0: "authentic", 1: "tampered"}):
    model = ForgeryClassifier(pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # If the file is a PDF, convert all pages to images
    if image_path.lower().endswith('.pdf'):
        pdf_pages = convert_from_path(image_path, dpi=300)
        for i, img_page in enumerate(pdf_pages):
            print(f"\n--- PDF page {i+1} ---")
            img = img_page.convert("RGB")
            input_tensor = preprocess(img).unsqueeze(0).to(device)
            with torch.no_grad():
                output = model(input_tensor)
                _, pred = torch.max(output, 1)
                pred_label = pred.item()
                prob = torch.softmax(output, dim=1)[0, pred_label].item()
            print(f"Prediction: {label_map[pred_label]} ({prob * 100:.1f}% confidence)")
    else:
        # Assume it's a single image file
        img = Image.open(image_path).convert("RGB")
        input_tensor = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(input_tensor)
            _, pred = torch.max(output, 1)
            pred_label = pred.item()
            prob = torch.softmax(output, dim=1)[0, pred_label].item()
        print(f"Prediction: {label_map[pred_label]} ({prob * 100:.1f}% confidence)")
    return

if __name__ == "__main__":
    # Use a PDF *or* image path below
    image_path = "/Users/apple/Desktop/Fraud Detection/temp_images/tampered_tampered/page_1.png"
    model_path = "/Users/apple/Desktop/Fraud Detection/modelv1/best_model.pth"
    predict_image(image_path, model_path)
