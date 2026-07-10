import numpy as np
import os
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

DATA_PATH = os.path.join('MP_Data')

# 🔥 UPDATED ACTIONS
actions = np.array(['Hello','I_Love_You','See','Yes','No','Thanks','Please'])

no_sequences = 200
sequence_length = 30

label_map = {label:num for num, label in enumerate(actions)}

sequences, labels = [], []

for action in actions:
    for sequence in range(no_sequences):
        window = []
        for frame_num in range(sequence_length):
            res = np.load(os.path.join(DATA_PATH, action, str(sequence), str(frame_num)+'.npy'))
            window.append(res)
        sequences.append(window)
        labels.append(label_map[action])

X = np.array(sequences)
y = to_categorical(labels).astype(int)

# ===== MODEL =====
model = Sequential()
model.add(LSTM(64, return_sequences=True, input_shape=(30,126)))
model.add(LSTM(128, return_sequences=True))
model.add(LSTM(64))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(X, y, epochs=30)

model.save('sign_model_new.h5')

print("✅ Model trained successfully!")