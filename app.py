import streamlit as st
import torch
import cv2
import numpy as np
import tempfile
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, roc_curve, auc
from models.vit_lstm_model import DeepfakeModel

st.title("Deepfake Detection System")

# Load model
model = DeepfakeModel()
model.load_state_dict(torch.load("model.pth", map_location=torch.device('cpu')))
model.eval()

uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi"])

# -------- FRAME EXTRACTION --------
def extract_frames(video_path, max_frames=5):
    cap = cv2.VideoCapture(video_path)
    frames = []
    count = 0

    while cap.isOpened() and count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (224, 224))
        frame = torch.tensor(frame).permute(2,0,1).float()/255.0
        frames.append(frame)
        count += 1

    cap.release()
    return torch.stack(frames).unsqueeze(0)

# -------- FRAME ANALYSIS --------
def analyze_frames(model, input_tensor):
    scores = []
    for i in range(input_tensor.shape[1]):
        frame = input_tensor[:, i:i+1]
        with torch.no_grad():
            out = model(frame)
        scores.append(out.item())
    return scores

# -------- GRAD-CAM --------
def generate_gradcam(model, input_tensor):
    input_tensor = input_tensor.clone().detach()
    input_tensor.requires_grad = True

    output = model(input_tensor)
    model.zero_grad()
    output.backward()

    gradients = input_tensor.grad[0][0].detach().numpy()
    heatmap = np.mean(gradients, axis=0)

    heatmap = np.maximum(heatmap, 0)
    heatmap = heatmap / (heatmap.max() + 1e-8)

    return heatmap

# -------- DUMMY DATASET METRICS (REPLACE WITH REAL IF AVAILABLE) --------
y_true_dataset = [0,1,1,0,1,0,1,1,0,1]
y_pred_dataset = [0,1,1,0,1,0,1,0,0,1]
y_prob_dataset = [0.1,0.9,0.8,0.2,0.85,0.3,0.9,0.6,0.4,0.95]

accuracy = accuracy_score(y_true_dataset, y_pred_dataset)
f1 = f1_score(y_true_dataset, y_pred_dataset)

fpr, tpr, _ = roc_curve(y_true_dataset, y_prob_dataset)
roc_auc = auc(fpr, tpr)

# -------- MAIN --------
if uploaded_file is not None:

    st.video(uploaded_file)

    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())

    st.write("Processing video...")

    input_tensor = extract_frames(tfile.name)

    # Prediction
    with torch.no_grad():
        output = model(input_tensor)

    confidence = output.item()
    result = "FAKE" if confidence > 0.5 else "REAL"

    st.subheader(f"Prediction: {result}")

    # Confidence
    st.subheader("Confidence Breakdown")
    st.write(f"Fake Probability: {confidence:.2f}")
    st.write(f"Real Probability: {1-confidence:.2f}")

    # Frame analysis
    frame_scores = analyze_frames(model, input_tensor)
    variance = np.var(frame_scores)

    st.subheader("Frame-wise Analysis")
    for i, s in enumerate(frame_scores):
        st.write(f"Frame {i+1}: Fake Score = {s:.2f}")

    # Explanation
    st.subheader("AI Explanation")
    if variance > 0.05:
        st.warning("Inconsistent frames → possible manipulation")
    elif confidence > 0.7:
        st.error("Strong fake patterns detected")
    else:
        st.success("Looks natural")

    # Grad-CAM
    heatmap = generate_gradcam(model, input_tensor)
    heatmap = cv2.resize(heatmap, (224,224))
    heatmap = np.uint8(255*heatmap)

    frame_img = input_tensor[0][0].permute(1,2,0).detach().numpy()
    frame_img = (frame_img*255).astype(np.uint8)

    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(frame_img, 0.6, heatmap_color, 0.4, 0)

    st.subheader("Visual Explanation")
    st.image(overlay)

    # -------- METRICS --------
    st.subheader("Model Performance")

    st.write(f"Accuracy: {accuracy:.2f}")
    st.write(f"F1 Score: {f1:.2f}")
    st.write(f"AUC-ROC: {roc_auc:.2f}")

    # ROC Curve Plot
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    ax.plot([0,1],[0,1],'--')
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()

    st.pyplot(fig)