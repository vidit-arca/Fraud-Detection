
# Document Forgery Detection using Deep Learning

This project is a deep-learning-powered tool for detecting document forgeries (tampering) in scanned images and PDFs. It includes scripts for model training, inference, and a web service for interactive predictions.




## Features

- Binary Classification: Detects if a document is authentic or tampered.

- Multi-format Support: Handles checks on both image files (.png, .jpg, .jpeg) and multi-page PDFs.

- State-of-the-Art Backbone: Uses EfficientNet-B0 as the feature extractor.

- Custom Training: Supports model training with data augmentation, early stopping,  and class-weighted loss for imbalanced datasets.

- Interactive Web App: User-friendly FastAPI interface for document evaluation.


## How It Works


Data Preparation
- Place labeled documents (images and/or PDFs) into subfolders within a root dataset directory:
- dataset/
- authentic/
- tampered/

- Each subfolder (authentic, tampered) should contain the respective samples, with images (.png, .jpg, .jpeg) and/or PDFs.

- For PDFs, each page is automatically converted into an image for per-page analysis.

Training:

Launch training with:
- python train.py

The script:

- Scans and indexes all images and PDF pages in dataset/

- Applies image augmentations and splits data into training/validation

- Handles imbalanced data by using class weights in the loss function

- Trains an EfficientNet-B0-based binary classifier

- Implements early stopping to avoid overfitting

- Saves the best-performing model as best_model.pth

Inference/Classifying New PDFs:

- Command Line

To predict on a single image or PDF, edit the file paths in inference.py and run:
- python inference.py
Prints predictions and probability/confidence scores for each image or PDF page

Web User Interface

-Start the FastAPI server:

- uvicorn main:app --reload

Open http://localhost:8000 in your web browser

Upload an image or PDF and instantly receive authenticity predictions



## Prerequisites

- Python 3.8+ recommended

- Required Python libraries (see requirements.txt):

- torch, torchvision, tqdm, opencv-python, Pillow, scikit-learn, pdf2image, matplotlib

- Poppler: Required by pdf2image for PDF rendering (install via package manager, e.g., sudo apt-get install poppler-utils on Ubuntu)

- (For web mode) FastAPI, Jinja2, Uvicorn
## Setup & Usage

Install dependencies:

- pip install -r requirements.txt
Prepare your dataset:


dataset/
- ├── authentic/
- ├── real1.jpg
- └── real2.pdf
- ├── tampered/
- ├── fake1.png
- └── fake2.pdf

Place each document in the correct subfolder by label. PDFs are automatically split into images for training.

Train the model:

- python train.py
- The best model is saved as best_model.pth.

Run inference/classify new documents:

Update the input file paths in inference.py

- python inference.py

Web app (multiple files, user-friendly):

- uvicorn main:app --reload

Visit http://localhost:8000, upload your file, and view results.
