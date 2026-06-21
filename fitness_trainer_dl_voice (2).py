
# Fitness Trainer AI (Deep Learning + Voice Assistant)
# -----------------------------------------------
# Requirements:
# pip install gradio mediapipe opencv-python numpy tensorflow pyttsx3

import gradio as gr
import mediapipe as mp
import cv2
import numpy as np
import time
import pyttsx3
from tensorflow.keras.models import load_model

# -------------------------------
# Voice Engine
# -------------------------------
engine = pyttsx3.init()
engine.setProperty("rate", 170)
engine.setProperty("volume", 1.0)

last_spoken = ""
last_time = 0

def speak(text, mute=False):
    global last_spoken, last_time
    if mute:
        return
    now = time.time()
    if text != last_spoken and now - last_time > 2:
        engine.say(text)
        engine.runAndWait()
        last_spoken = text
        last_time = now

# -------------------------------
# Load Deep Learning Model
# -------------------------------
model = load_model("exercise_model.h5")
labels = ["Squat", "Push-up", "Idle"]

# -------------------------------
# MediaPipe Pose
# -------------------------------
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose()

# -------------------------------
# Rep Counter
# -------------------------------
rep_count = 0
prev_exercise = "Idle"

# -------------------------------
# Simple Form Check (Squat)
# -------------------------------
def bad_squat_posture(landmarks):
    shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    return abs(shoulder.y - hip.y) < 0.05

# -------------------------------
# Frame Processing
# -------------------------------
def process_frame(frame, mute):
    global rep_count, prev_exercise

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(image)

    if not result.pose_landmarks:
        speak("No pose detected", mute)
        return frame, "No Pose", "Stand in frame"

    landmarks = []
    for lm in result.pose_landmarks.landmark:
        landmarks.extend([lm.x, lm.y])

    landmarks = np.array(landmarks).reshape(1, -1)

    prediction = model.predict(landmarks, verbose=0)
    exercise = labels[np.argmax(prediction)]

    if prev_exercise in ["Squat", "Push-up"] and exercise == "Idle":
        rep_count += 1
        if rep_count % 5 == 0:
            speak(f"{rep_count} reps completed", mute)

    prev_exercise = exercise

    feedback = "Good form"
    if exercise == "Squat" and bad_squat_posture(result.pose_landmarks.landmark):
        feedback = "Keep your back straight"
        speak(feedback, mute)

    speak(f"{exercise} detected", mute)

    mp_drawing.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    cv2.putText(frame, f"Exercise: {exercise}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Reps: {rep_count}", (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    return frame, exercise, feedback

# -------------------------------
# Gradio UI
# -------------------------------
def create_app():
    with gr.Blocks(title="Fitness Trainer AI (Deep Learning + Voice)") as demo:
        gr.Markdown("# 🏋️ Fitness Trainer AI (Deep Learning + Voice Assistant)")

        with gr.Tab("Live Exercise Detection"):
            webcam = gr.Image(sources=["webcam"], type="numpy", label="Webcam Feed")
            mute = gr.Checkbox(label="🔇 Mute Voice", value=False)

            out_img = gr.Image(label="Processed Feed")
            out_ex = gr.Textbox(label="Detected Exercise")
            out_fb = gr.Textbox(label="Feedback")

            webcam.stream(
                fn=process_frame,
                inputs=[webcam, mute],
                outputs=[out_img, out_ex, out_fb],
                api_name=False
            )

    return demo

if __name__ == "__main__":
    app = create_app()
    app.launch()
