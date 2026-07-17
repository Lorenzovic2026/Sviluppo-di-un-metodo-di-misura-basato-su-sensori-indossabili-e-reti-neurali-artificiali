#Importazione delle librerie necessarie
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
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
from scipy.stats import skew,kurtosis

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

#Inizializzazione parametri
liv_int=3
n_neuroni=[80,30,10]
n_epochs=180
l2_reg=0.0008
Dout=0.0
BN=False
tasso_appr=0.001
momento=0.75
int_act_fun='sigmoid'
out_act_fun='linear'
tipo_errore=0
numero_prove=100

#Alcuni tipi di funzione di attivazione
#'sigmoid';'relu';'tanh';'softsign';'softmax';'selu';'linear'

#Riempimento eventuali parti mancanti vettore neuroni con fattore progressivo 1/2
while len(n_neuroni)<liv_int:
    n_neuroni.append(n_neuroni[-1]//2)

if int_act_fun=='sigmoid':
    ker_initial='glorot_uniform'
else:
    ker_initial='he_uniform'

train_e=[]
test_e=[]
for i in range(numero_prove):
    #Train test split (85% e 15%) #train set verrà a sua volta suddiviso in train e validation (70%-15%-15%)
    rs=np.random.randint(0,10000000)
    if i==0:
        rs=42
    x_train_toscale,x_test_toscale,y_train,y_test=train_test_split(X,y,test_size=0.15,random_state=rs)
    
    #Normalizzazione dei dati
    scaler=StandardScaler()
    x_train=scaler.fit_transform(x_train_toscale)
    x_test=scaler.transform(x_test_toscale)
    y_train/=180
    y_test/=180
    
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
    #model.add(Dense(units=n_output, activation='linear'))
    
    
    #Compilazione del modello
    sgd=SGD(learning_rate=tasso_appr,momentum=momento)
    model.compile(loss='mean_squared_error',optimizer=sgd) 
    
    #Stampa un riepilogo del modello creato
    if i==0:
        model.summary()
    print("Model processing "+str(i)+"\n")
    
    #Implementazione di early stopping
    early_stop=EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        min_delta=0.00001
    )
    
    #Allenamento del modello sui dati di train
    history=model.fit(
        x=x_train,y=y_train,
        epochs=n_epochs,
        validation_split=3/17,
        #validation_data=(x_test, y_test),
        callbacks=[early_stop],
        shuffle=True,
        verbose=0
    )
    
    #Calcolo errori in fase di train e test
    if tipo_errore:
        train_mse=model.evaluate(x_train,y_train,verbose=0)
        test_mse=model.evaluate(x_test,y_test,verbose=0)
    else:
        y_train_pred=model.predict(x_train,verbose=0)
        y_test_pred=model.predict(x_test,verbose=0)
        train_mse=np.mean(np.abs(y_train_pred-y_train))*180
        test_mse=np.mean(np.abs(y_test_pred-y_test))*180
    
    train_e.append(train_mse) #salva i valori nella lista
    test_e.append(test_mse)

#Stampa le n prove con media aritmetica e deviazione standard di train error e test error
print("\n\n")
for i in range(numero_prove):
    print("Train err "+str(i)+": "+str(train_e[i])+"; Test err "+str(i)+": "+str(test_e[i])+"\n")

if numero_prove>1:
    train_avg=np.nanmean(train_e)
    test_avg=np.nanmean(test_e)
    train_std=np.nanstd(train_e,ddof=1)
    test_std=np.nanstd(test_e,ddof=1)
    
    train_skw=skew(train_e,nan_policy='omit')
    test_skw=skew(test_e,nan_policy='omit')
    train_kts=kurtosis(train_e,fisher=False,nan_policy='omit')
    test_kts=kurtosis(test_e,fisher=False,nan_policy='omit')
    
    print(f"\nTrain err avg: {train_avg:.3f}; Test err avg: {test_avg:.3f}"+"\n")
    print(f"Train err std: {train_std:.3f}; Test err std: {test_std:.3f}"+"\n")
    if numero_prove>9: #con pochi campioni skewness e kurtosis non servono
        print(f"\nTrain err skw: {train_skw:.3f}; Test err skw: {test_skw:.3f}"+"\n")
        print(f"Train err kts: {train_kts:.3f}; Test err kts: {test_kts:.3f}"+"\n")
