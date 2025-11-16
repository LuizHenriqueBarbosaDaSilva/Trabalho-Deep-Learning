from keras.applications import EfficientNetB0
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, GlobalAveragePooling2D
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

# Backbone EfficientNet (sem o topo original)
model.add(EfficientNetB0(
    include_top=False,
    weights=None,         # coloque "imagenet" para usar pesos pré-treinados
    input_shape=inputShape
))

# Camadas de classificação
model.add(GlobalAveragePooling2D())
model.add(Dropout(0.2))
model.add(Dense(512, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(10, activation='softmax'))

model.summary()

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

minhaLeNetModel = model.fit(XTrain, yTrain, batch_size=batchSize, epochs=epochs, validation_data=(XTest, yTest))

class_names = ['avião', 'automóvel', 'pássaro', 'gato', 'cervo', 'cachorro', 'sapo', 'cavalo', 'navio', 'caminhão']
#esperado2 = yTest
#previsto2 = model.predict(XTest)
#print(classification_report(esperado2, previsto2, target_names=class_names))

esperado2 = np.argmax(yTest, axis=1)
previsto2 = np.argmax(model.predict(XTest), axis=1)

print(classification_report(esperado2, previsto2, target_names=class_names))