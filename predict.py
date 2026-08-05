import torch
import cv2
from models.vit_lstm_model import DeepfakeModel

print("Loading model...")

model = DeepfakeModel()
model.load_state_dict(torch.load("model.pth"))
model.eval()

print("Model loaded")

img = cv2.imread("frames/fake/aagfhgtpmv/frame_0.jpg")

print("Image loaded:", img is not None)

if img is None:
    print("Image not found! Fix path.")
    exit()

img = cv2.resize(img, (224,224))
print("Image resized")

img = torch.tensor(img).permute(2,0,1).float()/255.0
img = img.unsqueeze(0).unsqueeze(0)

print("Running prediction...")

with torch.no_grad():
    output = model(img)

print("Output value:", output.item())
print("Fake" if output.item() > 0.5 else "Real")
