import cv2
import os

def extract_frames(video_folder, output_folder, max_frames = 5):
    os.makedirs(output_folder, exist_ok=True)

    for video in os.listdir(video_folder):
        video_path = os.path.join(video_folder, video)
        cap = cv2.VideoCapture(video_path)

        count = 0
        video_name = video.split(".")[0]
        save_path = os.path.join(output_folder, video_name)
        os.makedirs(save_path, exist_ok=True)

        while cap.isOpened() and count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (224, 224))
            cv2.imwrite(f"{save_path}/frame_{count}.jpg", frame)
            count += 1

        cap.release()

# RUN FOR BOTH
extract_frames("dataset/real", "frames/real")
extract_frames("dataset/fake", "frames/fake")

print("Frames extracted")