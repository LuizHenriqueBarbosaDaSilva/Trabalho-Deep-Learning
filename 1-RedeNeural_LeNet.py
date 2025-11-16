import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras import backend as K
from keras import utils as utls
from keras.datasets import cifar10
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Activation, Flatten, Dense
from sklearn.metrics import classification_report

imageRows, imageCols = 32, 32
batchSize = 256
numClasses = 10
epochs = 20

(XTrain, yTrain), (XTest, yTest) = cifar10.load_data()

XTrain = XTrain.astype('float32')
XTest = XTest.astype('float32')
XTrain = XTrain / 255.0
XTest = XTest / 255.0

yTrain = utls.to_categorical(yTrain, numClasses)
yTest = utls.to_categorical(yTest, numClasses)
inputShape = (imageRows, imageCols, 3)

model = Sequential()
model.add(Conv2D(64, (3,3), padding='same', input_shape=inputShape))
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2,2), strides=2))
model.add(Conv2D(50, (5,5), padding='same'))
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2,2), strides=2))
model.add(Flatten())
model.add(Dense(500))
model.add(Activation('relu'))
model.add(Dense(numClasses))
model.add(Activation('softmax'))
model.summary()

model.compile(optimizer="adam", loss='categorical_crossentropy', metrics=['accuracy'])

minhaLeNetModel = model.fit(XTrain, yTrain, batch_size=batchSize, epochs=epochs, validation_data=(XTest, yTest))

class_names = ['avião', 'automóvel', 'pássaro', 'gato', 'cervo', 'cachorro', 'sapo', 'cavalo', 'navio', 'caminhão']
#esperado2 = yTest
#previsto2 = model.predict(XTest)
#print(classification_report(esperado2, previsto2, target_names=class_names))

esperado2 = np.argmax(yTest, axis=1)
previsto2 = np.argmax(model.predict(XTest), axis=1)

print(classification_report(esperado2, previsto2, target_names=class_names))