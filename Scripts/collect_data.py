import cv2
import numpy as np
import os
import mediapipe as mp

# ===== ACTIONS (NEW DATA ONLY) =====
actions = np.array(['Yes', 'No', 'Thanks', 'Please'])

no_sequences = 200
sequence_length = 30

# ===== MEDIAPIPE SETUP =====
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ===== DATA PATH =====
DATA_PATH = os.path.join('MP_Data')

# ===== FUNCTION: EXTRACT KEYPOINTS =====
def extract_keypoints(results):
    lh = np.zeros(21*3)
    rh = np.zeros(21*3)

    if results.multi_hand_landmarks:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            hand = np.array([[res.x, res.y, res.z]
                             for res in hand_landmarks.landmark]).flatten()
            if idx == 0:
                lh = hand
            elif idx == 1:
                rh = hand

    return np.concatenate([lh, rh])

# ===== START CAMERA =====
cap = cv2.VideoCapture(0)

for action in actions:

    # create action folder if not exists
    action_path = os.path.join(DATA_PATH, action)
    os.makedirs(action_path, exist_ok=True)

    # count existing sequences (so no overwrite)
    existing_sequences = len(os.listdir(action_path))

    for sequence in range(existing_sequences, existing_sequences + no_sequences):

        # create sequence folder
        sequence_path = os.path.join(action_path, str(sequence))
        os.makedirs(sequence_path, exist_ok=True)

        for frame_num in range(sequence_length):

            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # draw landmarks
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        image,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

            # show text on screen
            if frame_num == 0:
                cv2.putText(image, f'STARTING {action}',
                            (100, 200),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 255, 0),
                            3)
                cv2.imshow('Data Collection', image)
                cv2.waitKey(1500)
            else:
                cv2.putText(image, f'{action} | Seq {sequence}',
                            (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 0, 255),
                            2)
                cv2.imshow('Data Collection', image)

            # extract keypoints
            keypoints = extract_keypoints(results)

            # save file
            npy_path = os.path.join(sequence_path, str(frame_num))
            np.save(npy_path, keypoints)

            # press q to exit
            if cv2.waitKey(10) & 0xFF == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                exit()

cap.release()
cv2.destroyAllWindows()