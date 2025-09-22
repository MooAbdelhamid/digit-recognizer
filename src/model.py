import tensorflow as tf
from tensorflow.keras import layers, models

def create_model(input_shape = (28,28), num_classes = 10):
    '''
    
    '''
    model = models.Sequential([
        layers.Flatten(input_shape = input_shape,),
        layers.Dense(128, activation = 'relu'),
        layers.Dropout(0.2), 
        layers.Dense(64, activation = 'relu'),
        layers.Dropout(0.2), 
        layers.Dense(10, activation = 'softmax')
    ])

    return model
