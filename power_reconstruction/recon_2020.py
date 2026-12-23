"""Train a network to reconstruct X-ray FEL temporal power and phase from
low-resolution temporal power plus spectral power (2020 study script).

Usage:
    python recon_2020.py --data-dir ./data --model-dir ./models --epochs 500

Paths default to the VD_DATA_DIR environment variable (or ./data), ./models
and ./plots.  Ported from standalone Keras / TF1 to tensorflow.keras (TF 2.x).
"""
import argparse
import os
import random
import time

import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sciio
from sklearn import metrics
from tensorflow import keras
from tensorflow.keras.models import model_from_json

import recon_utils as ru

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--data-dir", default=os.environ.get("VD_DATA_DIR", "data"),
                    help="folder with the training data (default: $VD_DATA_DIR or ./data)")
parser.add_argument("--model-dir", default="models", help="folder for saved models (default: ./models)")
parser.add_argument("--plot-dir", default="plots", help="folder for plots (default: ./plots)")
parser.add_argument("--epochs", type=int, default=500, help="training epochs (default: 500)")
parser.add_argument("--epoch-per-chunk", type=int, default=10, help="epochs between progress reports (default: 10)")
parser.add_argument("--no-plots", action="store_true", help="skip the interactive example plots at the end")
args = parser.parse_args()

model_path = args.model_dir
data_path = args.data_dir
save_path = args.plot_dir
os.makedirs(model_path, exist_ok=True)
os.makedirs(save_path, exist_ok=True)


fakefilename='SASE_recon_100000runs.mat'
#fakefilename='SASE_recon_1000runs.mat'
filename='GTclean.npy'
x_old_filename='xclean.npy'

use_fake_sase=1

dt=0.10182   # units of femtoseconds
df=0.411    # units?
XTCAV_res = 2   # femtoseconds FWHM
spec_res = 80   # meV FWHM
noise_t=0.1
noise_f=0.1

#-----------------------------
# load variables
#-----------------------------
if use_fake_sase:
    y0 = sciio.loadmat(os.path.join(data_path,fakefilename))['field']
    y = np.concatenate([np.abs(y0)**2,np.angle(y0)],axis=1)
else:
    y = np.load(os.path.join(data_path,filename))
#x_old = np.load(os.path.join(data_path,x_old_filename))

sigma_t=XTCAV_res/2.35/dt
sigma_f=.35*0.1          # NEED TO FIX THIS!!!!!!!!!!!!!!!

# Flag to either use complex network and field labels (use_complex=1) or real network and phase labels (use_phase=1).  If neither, uses real network and field labels.
use_complex=0
use_phase=1
#label_type='power_only'
label_type='full'
use_cnn=1

# training parameters
epochs=args.epochs
epoch_per_chunk=args.epoch_per_chunk
batch_size=1000
lr=5e-4
dropout=.05
train_noise=.1
addnoise=0.0
num_neur=30 # output1
num_filt=20
num_window=10

reload_model = False
reload_weights = False
retrain = True
ntrain=-1       # reduce number of training examples
naug=1
naugamp=0.5
ext_mult=3      # extend time domain to get more spectral resolution

test_frac = 0.2


if use_complex:
    savefile_prefix = os.path.join(model_path,'field_complex1')    # for saving models as you run
    reload_prefix = os.path.join(model_path,'field_complex1') # prefix for reloading models/weights, e.g. "temp" for "temp_model.json"
elif use_phase:
    savefile_prefix = os.path.join(model_path,'power3')    # for saving models as you run
    reload_prefix = os.path.join(model_path,'power3') # prefix for reloading models/weights, e.g. "temp" for "temp_model.json"
else:
    savefile_prefix = os.path.join(model_path,'power')    # for saving models as you run
    reload_prefix = os.path.join(model_path,'power') # prefix for reloading models/weights, e.g. "temp" for "temp_model.json"


# Remove phase information as check
#pspec_feats_train=np.zeros(pspec_feats_train.shape)
#pspec_feats_test=np.zeros(pspec_feats_test.shape)
#phase_GT_train=np.zeros(phase_GT_train.shape)
#phase_GT_test=np.zeros(phase_GT_test.shape)

# Load and split data
print('Loading data...',flush=True)
t0=time.time()
x_train,x_test,y_train,y_test = ru.prep_data_new(y,sigma_t=sigma_t,sigma_f=sigma_f,
                                test_frac=test_frac,use_phase=use_phase,label_type=label_type,
                                ntrain=ntrain,naug=naug,naugamp=naugamp,ext_mult=ext_mult)

print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)
print('Finished loading in %d seconds' % (time.time()-t0),flush=True)

# add noise to test
x_test_noise = ru.NoiseMult(x_test,noise_t,noise_f)
x_train_noise = ru.NoiseMult(x_train,noise_t,noise_f)

#-------------------------------------
# model parameters
num_feat=x_train.shape[1]
num_label=y_train.shape[1]
if not use_complex:
    num_neur=num_neur*2
num_t = int(num_label/2)

if use_cnn:
    x_train0=x_train.copy(); x_test0=x_test.copy()
    x_train=x_train.reshape(x_train.shape[0],x_train.shape[1], 1)
    x_test=x_test.reshape(x_test.shape[0],x_test.shape[1], 1)
    x_train_noise=x_train_noise.reshape(x_train.shape[0],x_train.shape[1], 1)
    x_test_noise=x_test_noise.reshape(x_test.shape[0],x_test.shape[1], 1)



noise_rate = train_noise**2/(1+train_noise**2)   # keras definition
if reload_model:
    print("reloading model... ")
    
    modelfile = reload_prefix + '_model.json'
    weightsfile = reload_prefix + '_weights.weights.h5'
    model = model_from_json(open(modelfile).read())
    model.load_weights(weightsfile)

else:
    if use_complex:
        model = ru.recon_model_complexnn(num_feat=num_feat,num_label=num_label,
                                num_neur=num_neur,f_drop=dropout,noise=noise_rate,
                                addnoise=addnoise)
    elif use_cnn:
        model = ru.recon_model_cnn(num_feat=num_feat,num_filt=num_filt,
                                num_window=num_window,num_label=num_label,
                                num_neur=num_neur,f_drop=dropout,noise=noise_rate,
                                addnoise=addnoise)
    else:
        model = ru.recon_model(num_feat=num_feat,num_label=num_label,
                                num_neur=num_neur,f_drop=dropout,noise=noise_rate,
                                addnoise=addnoise)
    if reload_weights:
        print("reloading model weights.. ")
        weightsfile = reload_prefix + '_weights.weights.h5'
        model.load_weights(weightsfile)

#print("\tDone.")


# Optimizers and metrics
#Ada=keras.optimizers.Adagrad(lr=lr, epsilon=1e-12, decay=0.000) #0.002 for relu #5,1e-10,0 originally
Adam=keras.optimizers.Adam(learning_rate=lr)
#RMS=keras.optimizers.RMSprop(lr=2, rho=0.9, epsilon=1e-10, decay=0.15)
#model.compile(loss='mean_squared_error', optimizer=Adam,metrics=['mse'])
if label_type == 'power_only' or use_phase == 0:
    model.compile(loss='mean_absolute_error', optimizer=Adam,metrics=['mae'])
else:
    model.compile(loss=ru.sine_loss, optimizer=Adam,metrics=['mae'])

#estimator = KerasRegressor(build_fn=gu.model, epochs=500, batch_size=75, verbose=1)
#history=estimator.fit(x_train,y_train)
n_chunk=int(epochs/epoch_per_chunk)
t0=time.time()
test_pow_err=np.zeros(n_chunk)
test_phase_err=np.zeros(n_chunk)
train_pow_err=np.zeros(n_chunk)
train_phase_err=np.zeros(n_chunk)
test_pred_mse=np.zeros(n_chunk)
train_pred_mse=np.zeros(n_chunk)
epoch_count=np.zeros(n_chunk)
if retrain:
    print('Training model...')
    for e in range(n_chunk):
        model.fit(x_train_noise, y_train, epochs=epoch_per_chunk, batch_size=batch_size, verbose=0)
        test_pred = model.predict(x_test_noise, verbose=0)
        train_pred = model.predict(x_train_noise, verbose=0)
        epoch_count[e]=(e+1)*epoch_per_chunk
        t_e=time.time()-t0
        if label_type=='power_only':
            test_pred_mse[e]=metrics.mean_squared_error(test_pred,y_test)
            train_pred_mse[e]=metrics.mean_squared_error(train_pred,y_train)
            print('%d/%d epochs in %d seconds, train error: %0.4f, test error: %0.4f' % (epoch_count[e],epochs,t_e,100*train_pred_mse[e],100*test_pred_mse[e]),flush=True)
        else:
            test_pow_err[e],test_phase_err[e] = ru.calc_err(test_pred,y_test)
            train_pow_err[e],train_phase_err[e] = ru.calc_err(train_pred,y_train)
            print('%d/%d epochs in %d seconds, power/phase train: %0.3f/%0.3f, test: %0.3f/%0.3f' % (epoch_count[e],epochs,t_e,train_pow_err[e],train_phase_err[e],
                test_pow_err[e],test_phase_err[e]),flush=True)
                
        ru.save_model(model,savefile_prefix, verbose=0, overwrite='yes')


#-----------------------------
# post processing
#-----------------------------
if use_cnn:
    x_test=x_test0.copy(); x_train=x_train0.copy()

z=x_test[:,160:]
z1=np.roll(z,shift=1,axis=0)*0
x_test[:,-158:]=z1


noise_t=0.1; noise_f=0.1
x_test_noise = ru.NoiseMult(x_test,noise_t,noise_f)
x_train_noise = ru.NoiseMult(x_train,noise_t,noise_f)

if use_cnn:
    x_train=x_train.reshape(x_train.shape[0],x_train.shape[1], 1)
    x_test=x_test.reshape(x_test.shape[0],x_test.shape[1], 1)
    x_train_noise=x_train_noise.reshape(x_train.shape[0],x_train.shape[1], 1)
    x_test_noise=x_test_noise.reshape(x_test.shape[0],x_test.shape[1], 1)


pred_test = model.predict(x_test_noise, verbose=0)
#pred_train = model.predict(x_train*noise)
pred_train = model.predict(x_train_noise, verbose=0)



if not args.no_plots:
    j=1; plt.plot(x_test[j,:]); plt.plot(x_test_noise[j,:]);

if not use_phase and label_type != 'power_only':
    y_plot_test = ru.Comp2Phase(y_test,removeLowPowPhase=1)
    pred_plot_test = ru.Comp2Phase(pred_test,removeLowPowPhase=1,setZeroPhase=1,y_GT=y_plot_test)
    y_plot_train = ru.Comp2Phase(y_train,removeLowPowPhase=1)
    pred_plot_train = ru.Comp2Phase(pred_train,removeLowPowPhase=1,setZeroPhase=1,y_GT=y_plot_test)
else:
    y_plot_test=y_test
    pred_plot_test=pred_test
    y_plot_train=y_train
    pred_plot_train=pred_train


meanerr_power,meanerr_phase,medianerr_power,medianerr_phase = ru.calc_err(y_plot_test,pred_plot_test,calc_median=True)
print('New prediction errors (mean/median): power: %0.3f, %0.3f phase: %0.3f, %0.4f' %
            (meanerr_power,medianerr_power,meanerr_phase,medianerr_phase))

#XZmeanerr_power,XZmeanerr_phase,XZmedianerr_power,XZmedianerr_phase=ru.calc_err(y_plot,XZpred_test)
#print('Old Prediction errors (mean/median): power: %0.3f, %0.3f phase: %0.3f, %0.4f' %
#            (XZmeanerr_power,XZmedianerr_power,XZmeanerr_phase,XZmedianerr_phase))


for j in ([] if args.no_plots else np.arange(10,15)):
    predj=pred_plot_test[j,:];
    #predj=XZpred_test[j,:];
    yj=y_plot_test[j,:]
    ru.plot_pred(predj,yj)
    plt.plot(x_test_noise[j,30:-30])
    plt.pause(2)


#for j in np.arange(5,10):
#    predj=pred_plot_train[j,:];
#    #predj=XZpred_test[j,:];
#    yj=y_plot_train[j,:]
#    ru.plot_pred(predj,yj)
#    plt.pause(2)
#
