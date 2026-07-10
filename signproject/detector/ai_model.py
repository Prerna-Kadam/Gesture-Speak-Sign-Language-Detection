import os
import numpy as np
import cv2
import mediapipe as mp
from tensorflow.keras.models import load_model

# ===== MODEL LOAD =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "sign_model_new.h5")

model = load_model(MODEL_PATH, compile=False)

actions = np.array(["Hello","I_Love_You","See","Yes","No","Thanks","Please"])
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


sequence = []

def extract_keypoints(results):
    lh = np.zeros(21*3)
    rh = np.zeros(21*3)

    if results.multi_hand_landmarks:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            hand = np.array([[res.x, res.y, res.z] for res in hand_landmarks.landmark]).flatten()
            if idx == 0:
                lh = hand
            elif idx == 1:
                rh = hand

    return np.concatenate([lh, rh])



def predict_frame(frame):
    global sequence

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image)

    # 🔥 DRAW KEYPOINTS HERE
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    keypoints = extract_keypoints(results)

    sequence.append(keypoints)
    sequence = sequence[-30:]
    if not results.multi_hand_landmarks:
        sequence = []          #change kiya ye




    text = "No Sign"

    if len(sequence) == 30 and results.multi_hand_landmarks:
        res = model.predict(np.expand_dims(sequence, axis=0))[0]
        if np.max(res) > 0.85:   #ye bhi chnage kiya pehle 0.9 tha
            text = actions[np.argmax(res)]

    return text










