import os
from pdf2image import convert_from_path
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

def scan_data_folder(data_root, temp_img_root="temp_images", dpi=300):
    class_map = {"authentic": 0, "tampered": 1}
    image_paths, labels = [], []
    os.makedirs(temp_img_root, exist_ok=True)

    for cls_name, cls_label in class_map.items():
        cls_folder = os.path.join(data_root, cls_name)
        for fname in os.listdir(cls_folder):
            fpath = os.path.join(cls_folder, fname)
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_paths.append(fpath)
                labels.append(cls_label)
            elif fname.lower().endswith('.pdf'):
                # Convert PDF to images
                out_dir = os.path.join(temp_img_root, f"{cls_name}_{os.path.splitext(fname)[0]}")
                page_imgs = convert_from_path(fpath, dpi=dpi)
                for i, page_img in enumerate(page_imgs):
                    os.makedirs(out_dir, exist_ok=True)
                    out_img_path = os.path.join(out_dir, f"page_{i+1}.png")
                    page_img.save(out_img_path, "PNG")
                    image_paths.append(out_img_path)
                    labels.append(cls_label)
    return image_paths, labels


class ImageForgeryDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
        ])
    def __len__(self):
        return len(self.image_paths)
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert("RGB")
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

# Usage Example:
if __name__ == "__main__":
    # ====== Just set this! ======
    DATA_ROOT = "dataset"  # <-- path to your dataset folder (see above)
    # ============================

    image_paths, labels = scan_data_folder(DATA_ROOT)
    dataset = ImageForgeryDataset(image_paths, labels)
    print(f"Loaded {len(dataset)} samples")
    # Now pass 'dataset' to a DataLoader for training as usual
