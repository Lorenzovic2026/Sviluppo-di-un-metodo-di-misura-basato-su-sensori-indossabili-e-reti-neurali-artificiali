import pandas as pd
import numpy as np

file_path='dataset_unito.csv'

data=np.genfromtxt(file_path,delimiter=',',dtype=float,invalid_raise=False) #carica file con delimitatore ','
data=data[~np.isnan(data).any(axis=1)]  #rimuove righe con NaN

#Labels
labels=data[:,-1]

etichette=pd.Series(labels)

valori_possibili=etichette.value_counts()

print(valori_possibili)