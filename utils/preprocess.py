import cv2
import os

def extract_frames(video_path, output_folder, max_frames=20):
    cap = cv2.VideoCapture(video_path)
    count = 0

    while cap.isOpened() and count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (224, 224))
        cv2.imwrite(f"{output_folder}/frame_{count}.jpg", frame)
        count += 1

    cap.release()