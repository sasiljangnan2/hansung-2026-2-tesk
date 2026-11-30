# -*- coding: utf-8 -*-
"""
Created on Tue Nov 14 00:15:14 2023

@author: BigData
"""



import tensorflow as tf
import tensorflow.keras.datasets as ds
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dropout, Dense, Input
from tensorflow.keras.optimizers import Adam
#%% Data handling
(x_train, y_train), (x_test, y_test)=ds.mnist.load_data()
x_train=x_train.reshape(60000, 28, 28, 1)
x_test=x_test.reshape(10000, 28, 28, 1)
x_train=x_train.astype(np.float32)/255.0  #0~1 normalization
x_test=x_test.astype(np.float32)/255.0 
y_train=tf.keras.utils.to_categorical(y_train, 10)
y_test=tf.keras.utils.to_categorical(y_test, 10)

#%% CNN Modeling
cnn=Sequential()
cnn.add(Input(shape=(28,28,1)))
cnn.add(Conv2D(32, (3,3), activation="relu"))
cnn.add(Conv2D(32, (3,3), activation="relu"))
cnn.add(MaxPooling2D(pool_size=(2,2)))
cnn.add(Dropout(0.25))

cnn.add(Conv2D(64, (3,3), padding='valid',activation='relu'))
cnn.add(Conv2D(64, (3,3), padding='valid',activation='relu'))
cnn.add(MaxPooling2D(pool_size=(2,2)))
cnn.add(Dropout(0.25))

cnn.add(Flatten())
cnn.add(Dense(units=512, activation="relu"))
cnn.add(Dropout(0.5))
cnn.add(Dense(units=10, activation="softmax"))

cnn.compile(loss="categorical_crossentropy", optimizer=Adam(learning_rate=0.001), metrics=["accuracy"])
cnn.fit(x_train, y_train, batch_size=128, epochs=100, validation_data=(x_test, y_test), verbose=2)

cnn.save("cnn_v2_mnist.keras") #:Save trained CNN Model

res=cnn.evaluate(x_test, y_test, verbose=0)
print("=====================================")
print("Accuracy", res[1]*100)