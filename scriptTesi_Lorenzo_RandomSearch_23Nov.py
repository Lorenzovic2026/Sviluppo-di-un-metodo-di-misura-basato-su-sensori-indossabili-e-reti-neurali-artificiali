#Importazione delle librerie necessarie
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense #Activation
from tensorflow.keras.layers import Input
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2
from tensorflow.keras.layers import Dropout,BatchNormalization
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.signal import find_peaks,butter,filtfilt
from scipy.io import savemat
from sklearn.model_selection import RandomizedSearchCV
from scikeras.wrappers import KerasRegressor
from sklearn.metrics import make_scorer,mean_absolute_error


def lowpass(signal,cutoff,fs,order=4):
    b,a=butter(order,cutoff/(fs/2),btype="low")
    return filtfilt(b,a,signal)
def estr_finestre_picchi(signal,win_len,step,threshold=None):
    """signal: array monodimensionale
    win_len: lunghezza finestra
    step: passo dello scorrimento standard
    threshold: ampiezza minima per considerare un picco"""
    finestre=[]
    posizioni=[]
    i=0
    while i+win_len<=len(signal):
        finestra=signal[i:i+win_len]
        #Per trovare i picchi nella finestra
        peaks,properties=find_peaks(finestra,height=threshold)
        if len(peaks)==0:
            #Se non c’è alcun picco si esegue uno scorrimento normale
            finestre.append(finestra)
            posizioni.append(i)
            i+=step
        else:
            #Per prendere il picco più alto
            peak_idx=peaks[np.argmax(finestra[peaks])]
            peak_global=i+peak_idx
            #Per centrare la finestra sul picco
            start=max(0,peak_global-win_len//2)
            end=start+win_len
            #Per evitare di sforare dai limiti
            if end>len(signal):
                end=len(signal)
                start=end-win_len
            finestre.append(signal[start:end])
            posizioni.append(start)
            #Fine della finestra centrata
            i=end
    return np.array(finestre),np.array(posizioni)


file_path='dataset_unito.csv'

#Caricamento file di tipo csv con gestione righe malformate (l'uso di np.genfromtxt permette di ignorare righe con errori o valori mancanti)
data=np.genfromtxt(file_path,delimiter=',',dtype=float,invalid_raise=False) #invalid_raise=False fa sì che il caricamento non si blocchi per righe malformate ma le inserisca come righe con NaN

#Rimuove righe con valori NaN (righe malformate o incomplete)
data=data[~np.isnan(data).any(axis=1)]

#Dal dataset intero con shape prende il numero di righe e colonne.
n_rows,n_cols=data.shape
print(f"File caricato con {n_rows} righe e {n_cols} colonne\n")

x_accx=data[:,range(476,952)] #end è escluso
x_accz=data[:,range(1428,1904)]
x_gyry=data[:,range(2380,2856)]
x_magx=data[:,range(3332,3808)]
x_magz=data[:,range(4284,4760)]

#Estrazione segnali
accx=x_accx.mean(axis=0)
accz=x_accz.mean(axis=0)
gyry=x_gyry.mean(axis=0)
magx=x_magx.mean(axis=0)
magz=x_magz.mean(axis=0)

WIN_LEN=64
STEP=32
THRESHOLD=None

fs=100
cutoff=10
accx_f=lowpass(accx,cutoff,fs)
accz_f=lowpass(accz,cutoff,fs)
gyry_f=lowpass(gyry,cutoff,fs)
magx_f=lowpass(magx,cutoff,fs)
magz_f=lowpass(magz,cutoff,fs)
accx_vel=np.cumsum(accx_f/fs)
accx_pos=np.cumsum(accx_f/fs**2)
accz_vel=np.cumsum(accz_f/fs)
accz_pos=np.cumsum(accz_f/fs**2)
gyry_ang=np.cumsum(gyry_f/fs)

#Creazione dataset X
signals={
    "magx": magx_f,
    "magz": magz_f,
    "accx_vel": accx_vel,
    "accx_pos": accx_pos,
    "accz_vel": accz_vel,
    "accz_pos": accz_pos,
    "gyry_ang": gyry_ang
}

print("Generazione finestre centrate sui picchi")
#Estrazione delle finestre per ogni segnale
finestre={}
pos=None
for key,sig in signals.items():
    f,p=estr_finestre_picchi(sig,WIN_LEN,STEP,THRESHOLD)
    finestre[key]=f
    if pos is None:
        pos=p  #posizioni comuni

#Concatenazione di tutte le finestre
X=[]
for i in range(len(pos)):
    feat=np.concatenate([finestre[k][i] for k in signals.keys()])
    X.append(feat)
X=np.array(X)
print(f"Dataset generato. Dimensione={X.shape}")

#Allineamento target y
y_original=data[:,-1]
y_windowed=[np.mean(y_original[start:start+WIN_LEN]) for start in pos]
y=np.array(y_windowed).reshape(-1,1)

#Esportazione CSV+MAT
np.savetxt("dataset_centrato.csv",X,delimiter=",")
savemat("dataset_centrato.mat",{"X": X, "y": y})
print("Esportazione completata (CSV+MAT).\n")


x=np.concatenate((x_accx,x_accz,x_gyry,x_magx,x_magz),axis=1)


#Prende l'ultima colonna come vettore target
#y=data[:,-1].reshape(-1,1)

#Aggiorna il numero di features e output (parametri dinamici)
n_features=x.shape[1] #prende il numero di colonne della matrice x
n_output=1  #rimane 1 output (un valore per riga)

#Alcuni tipi di funzione di attivazione
#'sigmoid';'relu';'tanh';'softsign';'softmax';'selu';'linear'

#Train test split (85% e 15%) #train set verrà a sua volta suddiviso in train e validation (70%-15%-15%)
x_train_toscale,x_test_toscale,y_train,y_test=train_test_split(X,y,test_size=0.15,random_state=42)

#Normalizzazione dei dati
scaler=StandardScaler()
x_train=scaler.fit_transform(x_train_toscale)
x_test=scaler.transform(x_test_toscale)
y_train/=180
y_test/=180

def create_model(liv_int=1,n_neuroni=[10,0,0],n_epochs=10,l2_reg=0.0001,Dout=0.0,BN=False,tasso_appr=0.1,momento=0.9,int_act_fun='Sigmoid'):
    
    out_act_fun='linear'
    
    if int_act_fun=='sigmoid':
        ker_initial='glorot_uniform'
    else:
        ker_initial='he_uniform'
    
    n_features=X.shape[1]
    
    model=Sequential()
    model.add(Input(shape=(n_features,)))  #primo layer Input
    for i2 in range(liv_int):
        model.add(Dense(units=n_neuroni[i2],activation=int_act_fun,kernel_initializer=ker_initial,kernel_regularizer=l2(l2_reg)))
        if BN:
            model.add(BatchNormalization())
        if Dout>0:
            model.add(Dropout(Dout*2**-i2))
    model.add(Dense(units=n_output,activation=out_act_fun))

    #Compilazione del modello
    sgd=SGD(learning_rate=tasso_appr,momentum=momento)
    model.compile(loss='mean_squared_error',optimizer=sgd) 
    
    return model


model=KerasRegressor(
    model=create_model,  #ritorna un modello Keras
    validation_split=0.15,
    callbacks=[EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)],
    batch_size=32,
    verbose=0
)

iperparam={
    'model__liv_int': [1,2,3],
    'model__n_neuroni': [
        [120,40,10],
        [120,40,15],
        [120,40,10],
        [120,60,30],
        [100,50,25],
        [100,50,20],
        [100,30,10],
        [80,40,20],
        [80,30,10],
        [80,20,0],
        [60,30,15],
        [60,20,10],
        [50,25,5],
        [40,20,5],
        [40,10,0],
        [30,15,0],
        [150,70,30],
        [150,50,30],
        [150,50,10]
    ],
    'model__n_epochs': [60,80,100,120,150,175,185,200,220,250],
    'model__l2_reg': [0.00001,0.00002,0.00003,0.00005,0.00008,0.0001,0.0002,0.0003,0.0005,0.0008,0.001,0.002,0.003,0.005,0.008,0.01,0.015,0.018,0.02],
    'model__Dout': [0.0,0.1,0.2,0.3,0.4,0.5],
    'model__BN': [False,True],
    'model__tasso_appr': [0.0001,0.0002,0.0003,0.0005,0.0008,0.001,0.002,0.003,0.005,0.008,0.01,0.015,0.018,0.02],
    'model__momento': [0.7,0.75,0.8,0.85,0.9],
    'model__int_act_fun': ['sigmoid','relu','tanh']
}

mae_error=make_scorer(mean_absolute_error,greater_is_better=False)
random_search=RandomizedSearchCV(
    estimator=model,
    param_distributions=iperparam,
    n_iter=5, #numero di combinazioni pseudocasuali da testare
    cv=2,
    verbose=0,
    n_jobs=-1,
    scoring=mae_error
)

random_search.fit(x_train,y_train)

print("Migliori parametri:")
print(random_search.best_params_)
print("Miglior score:")
print(f"{-random_search.best_score_:.3f}")