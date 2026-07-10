# import cv2
# import numpy as np
# import mediapipe as mp
# from tensorflow.keras.models import load_model

# # Load model
# model = load_model("sign_model.h5")

# # Actions
# actions = np.array(["Hello", "I_Love_You", "See"])

# # Mediapipe
# mp_hands = mp.solutions.hands
# mp_drawing = mp.solutions.drawing_utils

# hands = mp_hands.Hands(
#     static_image_mode=False,
#     max_num_hands=2,
#     min_detection_confidence=0.7,
#     min_tracking_confidence=0.7
# )

# sequence = []

# def extract_keypoints(results):

#     lh = np.zeros(21*3)
#     rh = np.zeros(21*3)

#     if results.multi_hand_landmarks:
#         for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):

#             hand = np.array([[res.x,res.y,res.z] for res in hand_landmarks.landmark]).flatten()

#             if idx == 0:
#                 lh = hand
#             elif idx == 1:
#                 rh = hand

#     return np.concatenate([lh,rh])


# cap = cv2.VideoCapture(0)

# while cap.isOpened():

#     ret, frame = cap.read()

#     image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     results = hands.process(image)
#     image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

#     if results.multi_hand_landmarks:
#         for hand_landmarks in results.multi_hand_landmarks:
#             mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

#     keypoints = extract_keypoints(results)

#     sequence.append(keypoints)
#     sequence = sequence[-30:]

#     if len(sequence) == 30:

#         res = model.predict(np.expand_dims(sequence, axis=0))[0]
#         action = actions[np.argmax(res)]

#         cv2.putText(image, action,
#                     (50,50),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     1,
#                     (0,255,0),
#                     2)

#     cv2.imshow("Sign AI", image)

#     if cv2.waitKey(10) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# Load model
model = load_model("sign_model_new.h5")

# Actions
actions = np.array(["Hello","I_Love_You","See","Yes","No","Thanks","Please"])

# Mediapipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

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

            hand = np.array([[res.x,res.y,res.z] for res in hand_landmarks.landmark]).flatten()

            if idx == 0:
                lh = hand
            elif idx == 1:
                rh = hand

    return np.concatenate([lh,rh])


cap = cv2.VideoCapture(0)

while cap.isOpened():

    ret, frame = cap.read()

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image)               
    if not results.multi_hand_landmarks:              #ye abhi change kiya hai
        sequence = []
        text = "No Hand Detected"
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    text = "No Sign Detected"

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    keypoints = extract_keypoints(results)

    sequence.append(keypoints)
    sequence = sequence[-30:]

    if len(sequence) == 30 and results.multi_hand_landmarks:          #ye chnages kiya badme

        res = model.predict(np.expand_dims(sequence, axis=0))[0]

        confidence = np.max(res)

        if confidence > 0.9:
            text = actions[np.argmax(res)]
        else:
            text = "No Sign Detected"

    cv2.putText(image, text,
                (50,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2)

    cv2.imshow("Sign AI", image)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()