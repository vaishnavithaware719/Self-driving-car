"""
model.py
NVIDIA end-to-end CNN architecture for behavioral cloning (steering angle prediction).
"""
 
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Lambda, Conv2D, Dropout, Dense, Flatten
from utils import INPUT_SHAPE
 
 
def build_model(keep_prob=0.5):
    """Build and return the NVIDIA self-driving car CNN"""
    model = Sequential([
        Lambda(lambda x: x / 127.5 - 1.0, input_shape=INPUT_SHAPE),
        Conv2D(24, (5, 5), activation='elu', strides=(2, 2)),
        Conv2D(36, (5, 5), activation='elu', strides=(2, 2)),
        Conv2D(48, (5, 5), activation='elu', strides=(2, 2)),
        Conv2D(64, (3, 3), activation='elu'),
        Conv2D(64, (3, 3), activation='elu'),
        Dropout(keep_prob),
        Flatten(),
        Dense(100, activation='elu'),
        Dense(50, activation='elu'),
        Dense(10, activation='elu'),
        Dense(1)
    ])
    model.summary()
    return model
 
