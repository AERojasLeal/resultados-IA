#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import pandas as pd
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam

#=========================
# Leer Excel
#=========================

df = pd.read_excel("historico.xlsx")

datos = df.values

#=========================
# Convertir cada sorteo
# a vector binario de 39
#=========================

def convertir_vector(fila):

    v = np.zeros(39)

    for n in fila:
        v[int(n)-1] = 1

    return v

vectores = np.array([convertir_vector(f) for f in datos])

#=========================
# Crear ventanas
#=========================

window = 20

X=[]
Y=[]

for i in range(len(vectores)-window):

    X.append(vectores[i:i+window])
    Y.append(vectores[i+window])

X=np.array(X)
Y=np.array(Y)

print(X.shape)
print(Y.shape)

#=========================
# Modelo LSTM
#=========================

model = Sequential()

model.add(
    LSTM(
        128,
        input_shape=(window,39)
    )
)

model.add(Dense(64,activation="relu"))

model.add(Dense(39,activation="sigmoid"))

model.compile(

    optimizer=Adam(0.001),

    loss="binary_crossentropy",

    metrics=["accuracy"]

)

model.summary()

#=========================
# Entrenar
#=========================

model.fit(

    X,

    Y,

    epochs=100,

    batch_size=32,

    validation_split=0.2

)

#=========================
# Predicción
#=========================

entrada = vectores[-window:]

entrada = np.expand_dims(entrada,0)

probabilidades = model.predict(entrada)[0]

indices = np.argsort(probabilidades)[::-1]

prediccion = indices[:5]+1

print("Probabilidades")

for i,p in enumerate(probabilidades):
    print(i+1,round(float(p),4))

print()

print("Próximos números sugeridos:")

print(np.sort(prediccion))

