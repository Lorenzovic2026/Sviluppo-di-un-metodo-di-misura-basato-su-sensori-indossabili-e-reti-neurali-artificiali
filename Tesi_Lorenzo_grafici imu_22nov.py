import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

file_path='dataset_unito.csv'

# Caricamento CSV
data=np.genfromtxt(file_path, delimiter=',',dtype=float,invalid_raise=False)
data=data[~np.isnan(data).any(axis=1)]  # rimuove righe con NaN

x_accx=data[:,range(476,952)] #end è escluso
x_accz=data[:,range(1428,1904)]
x_gyry=data[:,range(2380,2856)]
x_magx=data[:,range(3332,3808)]
x_magz=data[:,range(4284,4760)]

#Labels
labels=data[:,-1]

#Labels possibili
valori_possibili=[0,30,45,90,120,135,150,180,-30,-45,-90,-120,-135,-150,-180]

df_gyry=pd.DataFrame(x_gyry) #modificabile con x_accx, x_accz, x_magx, x_magz

# Plot
plt.figure(figsize=(12,6))

for lbl in valori_possibili:
    mask=labels==lbl
    if np.sum(mask)==0:
        continue  #salta se non ci sono righe per questa label
    mean_curve=df_gyry[mask].mean(axis=0)
    plt.plot(mean_curve,label=f'Label {lbl}°')

plt.title("Curve medie del giroscopio Y per ciascuna label") #titolo da modificare all’occorrenza
plt.xlabel("Istante temporale")
plt.ylabel("Valore Gyro Y") #testo da modificare all’occorrenza
plt.legend(bbox_to_anchor=(1.05,1),loc='upper left')
plt.tight_layout()  #per evitare che la legenda tagli il grafico
plt.grid(True)
plt.show()