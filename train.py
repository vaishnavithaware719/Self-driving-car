"""
train.py
Trains the NVIDIA CNN model on driving_log.csv data collected from the
Udacity self-driving car simulator (Training Mode).
 
Run:
    python train.py -d data -n 10 -b 40
"""
 
import argparse
import os
 
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint
 
from model import build_model
from utils import batch_generator
 
np.random.seed(0)
 
 
def load_data(args):
    """Load driving_log.csv and split into train/validation sets"""
    data_df = pd.read_csv(
        os.path.join(args.data_dir, 'driving_log.csv'),
        names=['center', 'left', 'right', 'steering', 'throttle', 'brake', 'speed']
    )
 
    X = data_df[['center', 'left', 'right']].values
    y = data_df['steering'].values
 
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=args.test_size, random_state=0
    )
    return X_train, X_valid, y_train, y_valid
 
 
def train_model(model, args, X_train, X_valid, y_train, y_valid):
    """Train the model and save checkpoints after every epoch"""
    checkpoint = ModelCheckpoint(
        'model-{epoch:03d}.h5',
        monitor='val_loss',
        verbose=1,
        save_best_only=args.save_best_only,
        mode='auto'
    )
 
    model.compile(loss='mean_squared_error', optimizer='adam')
 
    model.fit(
        batch_generator(args.data_dir, X_train, y_train, args.batch_size, True),
        steps_per_epoch=args.samples_per_epoch // args.batch_size,
        epochs=args.nb_epoch,
        max_queue_size=1,
        validation_data=batch_generator(args.data_dir, X_valid, y_valid, args.batch_size, False),
        validation_steps=len(X_valid) // args.batch_size,
        callbacks=[checkpoint],
        verbose=1
    )
 
    model.save('model_final.h5')
    print("Training complete. Final model saved as model_final.h5")
 
 
def main():
    parser = argparse.ArgumentParser(description='Self-Driving Car Training Script')
    parser.add_argument('-d', '--data-dir', dest='data_dir', type=str, default='data')
    parser.add_argument('-t', '--test-size', dest='test_size', type=float, default=0.2)
    parser.add_argument('-k', '--keep-prob', dest='keep_prob', type=float, default=0.5)
    parser.add_argument('-n', '--nb-epoch', dest='nb_epoch', type=int, default=10)
    parser.add_argument('-s', '--samples-per-epoch', dest='samples_per_epoch', type=int, default=20000)
    parser.add_argument('-b', '--batch-size', dest='batch_size', type=int, default=40)
    parser.add_argument('-o', '--save-best-only', dest='save_best_only', type=bool, default=True)
    args = parser.parse_args()
 
    print('-' * 30)
    print('Training parameters')
    print('-' * 30)
    for k, v in vars(args).items():
        print(f'{k}: {v}')
    print('-' * 30)
 
    data = load_data(args)
    model = build_model(args.keep_prob)
    train_model(model, args, *data)
 
 
if __name__ == '__main__':
    main()
 
