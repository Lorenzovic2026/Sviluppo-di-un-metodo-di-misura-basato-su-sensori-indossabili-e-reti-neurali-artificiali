import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simpson

def edgeworth(x,avg,std,skw,kts):
    # Variabile standardizzata
    z=(x-avg)/std
    
    #Gaussiana standard
    y=np.exp(-z**2/2)/np.sqrt(2*np.pi)
    
    #Polinomi di Hermite
    H3=z**3-3*z
    H4=z**4-6*z**2+3
    H6=z**6-15*z**4+45*z**2-15
    
    #Edgeworth expansion
    corr=1+skw/6*H3+kts/24*H4+skw**2/72*H6
    
    return y*corr/std/simpson(y*corr/std,x)

#Inizializzazione
train_avg=0.0
train_std=1.0
train_skw=0.0
train_kts=3.0
test_avg=3.0
test_std=1.2
test_skw=0.5
test_kts=4.0

train_kts-=3
test_kts-=3

train_e=np.linspace(train_avg-5*train_std,train_avg+5*train_std,800)
test_e=np.linspace(test_avg-5*test_std,test_avg+5*test_std,800)

train_edge=edgeworth(train_e,train_avg,train_std,train_skw,train_kts)
test_edge=edgeworth(test_e,test_avg,test_std,test_skw,test_kts)

plt.figure(figsize=(10,6))
plt.plot(train_e,train_edge,color='green',label=f"Train Error\n µ  ={train_avg:.3f}\n σ  ={train_std:.3f}\n γ1={train_skw:.3f}\n γ2={train_kts+3:.3f}",linewidth=2)
plt.plot(test_e,test_edge,color='blue',label=f"Test Error\n µ  ={test_avg:.3f}\n σ  ={test_std:.3f}\n γ1={test_skw:.3f}\n γ2={test_kts+3:.3f}",linewidth=2)

plt.title("Distribuzione errori")
plt.xlabel("Errore")
plt.ylabel("Densità")
plt.grid(True)
plt.legend()
plt.show()