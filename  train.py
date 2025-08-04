import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from data_utils import scan_data_folder, ImageForgeryDataset
from model import ForgeryClassifier
from sklearn.model_selection import train_test_split
from copy import deepcopy
from collections import Counter

def train_model(image_paths, labels, epochs=30, batch_size=16, lr=1e-4, device="cpu"):
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=0.2, random_state=42
    )

    print(f"Train samples: {len(train_paths)}, label distribution: {Counter(train_labels)}")
    print(f"Val samples: {len(val_paths)}, label distribution: {Counter(val_labels)}")
    if len(val_paths) == 0:
        print("⚠️ Warning: Validation set is empty. Please add more data for meaningful evaluation.")

    train_dataset = ImageForgeryDataset(train_paths, train_labels)
    val_dataset = ImageForgeryDataset(val_paths, val_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    model = ForgeryClassifier(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}]")
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            loop.set_postfix(loss=running_loss / total, accuracy=100 * correct / total)

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                # Debug: print predictions and labels
                print(f"[Validation] preds: {preds.cpu().numpy()} | labels: {labels.cpu().numpy()}")

        val_acc = 100 * val_correct / val_total if val_total > 0 else 0.0
        print(f"Validation Accuracy after epoch {epoch+1}: {val_acc:.2f}%")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = deepcopy(model.state_dict())
            torch.save(best_model_state, "best_model.pth")
            print(f"✅ Saved model with best validation accuracy: {val_acc:.2f}%")

    print(f"Training complete. Best validation accuracy: {best_val_acc:.2f}%")
    return best_model_state

if __name__ == "__main__":
    # Set your dataset directory here containing 'authentic' and 'tampered' subfolders
    DATA_ROOT = "dataset"
    image_paths, labels = scan_data_folder(DATA_ROOT)
    print(f"Total dataset: {len(image_paths)} images (authentic: {labels.count(0)}, tampered: {labels.count(1)})")
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    train_model(
        image_paths=image_paths,
        labels=labels,
        epochs=30,
        batch_size=16,
        lr=1e-4,
        device=device,
    )
