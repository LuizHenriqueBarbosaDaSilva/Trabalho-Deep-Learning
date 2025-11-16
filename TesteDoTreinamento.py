import cv2
from keras.models import load_model
import numpy as np

# carregar modelo salvo
model = load_model("meu_modelo_cifar10.h5")

# classes do CIFAR-10
class_names = ['avião', 'automóvel', 'pássaro', 'gato', 'cervo',
               'cachorro', 'sapo', 'cavalo', 'navio', 'caminhão']

# carregar imagem
img = cv2.imread("teste4.png")        # coloque o nome da sua imagem
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # converter BGR → RGB

# redimensionar para 32x32 (tamanho do CIFAR-10)
img = cv2.resize(img, (32, 32))

# normalizar
img = img.astype("float32") / 255.0

# ajustar shape para (1, 32, 32, 3)
img = np.expand_dims(img, axis=0)

# previsão
pred = model.predict(img)
classe = np.argmax(pred)

print("Classe prevista:", class_names[classe])
print("Confiança:", pred[0][classe])