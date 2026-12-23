"""Utilities for X-ray FEL power/phase reconstruction from low-resolution
temporal power and spectral power (data preparation, losses, Keras models).

Ported from standalone Keras / TF1 to ``tensorflow.keras`` (TF 2.x).
"""
import os
import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
import scipy.io as sciio
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten, GaussianDropout, GaussianNoise

try:  # optional, only needed for recon_model_complexnn (https://github.com/ChihebTrabelsi/deep_complex_networks)
    import complexnn
except ImportError:
    complexnn = None


def prep_data_new(y,sigma_t=1e-2,sigma_f=1e-2,test_frac=0.2,use_phase=0,label_type='full',
                    ntrain=-1,naug=1,naugamp=0.05,ext_mult=0):

    npts=int(y.shape[1]/2)
    nex=y.shape[0];
    
    ynorm = Normalize(y,npts=npts,type='max')
    
    train_num = int(nex*(1-test_frac))
    test_num = int(nex*test_frac)
#    y_train = ynorm[:train_num,:]
#    y_test = ynorm[train_num:,:]
    randind = np.random.choice(nex,nex,replace=False)
    y_train = ynorm[randind[:train_num],:]
    y_test = ynorm[randind[train_num:],:]
            
#    # augment training data set only
    if naug>1:
        y_train = AugmentData(y_train,naug,amp=naugamp)
        y_train = Normalize(y_train,npts=npts,type='max')

        y_test = AugmentData(y_test,5,amp=naugamp)
        y_test = Normalize(y_test,npts=npts,type='max')
    
    power_feats_train,pspec_feats_train = MakeX(y_train,sigma_t=sigma_t,sigma_f=sigma_f,ext_mult=ext_mult)
    power_feats_test,pspec_feats_test = MakeX(y_test,sigma_t=sigma_t,sigma_f=sigma_f,ext_mult=ext_mult)

    power_GT_train=y_train[:,:npts]; phase_GT_train=y_train[:,npts:]
    power_GT_test=y_test[:,:npts]; phase_GT_test=y_test[:,npts:]

    x_train, y_train = prep_data(power_feats_train,pspec_feats_train,    power_GT_train,phase_GT_train,use_phase=use_phase,ntrain=ntrain,ext_mult=ext_mult)
    x_test, y_test = prep_data(power_feats_test,pspec_feats_test,    power_GT_test,phase_GT_test,use_phase=use_phase,ext_mult=ext_mult)
    
    if label_type=='power_only':
        y_train=y_train[:,:npts]
        y_test=y_test[:,:npts]
    
    return(x_train,x_test,y_train,y_test)
    
def prep_data(power,pspec,power_GT,phase_GT,use_phase=0,ntrain=-1,ext_mult=0):

    # normalize inputs
    medmax_pow = np.median(np.max(power,axis=1))
    medmax_pspec = np.median(np.max(pspec,axis=1))
    pow_norm = power/medmax_pow; pspec_norm = pspec/medmax_pspec
    
    # remove zeros
    #avg0_pspec = np.max(pspec_norm,axis=0)
    if ext_mult==0:
        pspec_cut = pspec_norm[:,65:95]
    else:
        pspec_cut = pspec_norm
    
    x_train=np.concatenate((pow_norm,pspec_cut),axis=1)
    phase_GT_max = DefZeroPhase(phase_GT,power_GT,use_center=True)      # define zero phase at max power
    phase_GT_clean = RemoveLowPowPhase(phase_GT_max,power_GT)

    if use_phase:
        y_train=np.concatenate((power_GT,phase_GT_clean),axis=1)
    else:
        ytemp = np.concatenate((power_GT,phase_GT_clean),axis=1)
        y_train = Phase2Comp(ytemp,method='separate')

    if ntrain>0:
        train_ind=np.random.choice(x_train.shape[0],ntrain,replace=False)
        x_train=x_train[train_ind,:]
        y_train=y_train[train_ind,:]

    return x_train, y_train

def prep_pred(power_pred,phase_pred):

    power_norm=np.max(power_pred,axis=1)
    power_pred_norm = power_pred/power_norm[:,np.newaxis]*np.pi
    phase_pred_clean = RemoveLowPowPhase(phase_pred,power_pred)
    pred = np.concatenate((power_pred_norm,phase_pred_clean),axis=1)

    return(pred)


def Normalize(y,npts=None,type='max'):

    yp=y[:,:npts]
    if type == 'max':
        ynorm = np.max(yp,axis=1)
    else:
        ynorm = np.sum(yp,axis=1)
    
    ynew=y.copy()
    ynew[:,:npts] = yp/ynorm[:,np.newaxis]
    
    return(ynew)

def RemoveLowPowPhase(phase,power,min_frac=0.01):

    nex=phase.shape[0]
    clean_phase=phase.copy()
    for j in range(nex):
        minpow = min_frac*np.max(power[j,:])
        pzone = np.where(power[j,:]>minpow)[0]
        pstart=pzone[0]; pend=pzone[-1]
        clean_phase[j,:pstart]=phase[j,pstart]
        clean_phase[j,pend:]=phase[j,pend]

    return(clean_phase)


def DefZeroPhase(phase,power,use_center=False):

    n=power.shape[0]
    m=power.shape[1]
    clean_phase = phase.copy()
        
    for j in range(n):
        if use_center:
            offset = phase[j,np.round(m/2).astype('int')]
        else:
            offset = phase[j,power[j,:]==np.max(power[j,:])][0]
        clean_phase[j,:] = phase[j,:]-offset
        
    return(clean_phase)

def Comp2Phase(y,removeLowPowPhase=0,setZeroPhase=0,y_GT=None):

    nex=y.shape[0]; npts=int(y.shape[1]/2)
    
    c=np.zeros([nex,npts]).astype('complex')
    c[:,:] = y[:,:npts] + 1j*y[:,npts:]
    
    c_power = np.abs(c)**2
    c_phase = np.angle(c)
    
    if setZeroPhase:
        c_phase = DefZeroPhase(c_phase,y_GT[:,:npts])
    c_phase = RemoveLowPowPhase(c_phase,c_power)
    
    y2 = np.concatenate((c_power,c_phase),axis=1)
    
    return(y2)
    
def Phase2Comp(y,method='separate'):

    nex=y.shape[0]; npts=int(y.shape[1]/2)
    
    y_amp=np.sqrt(y[:,:npts]); y_phase=y[:,npts:]
    y_c=y_amp*np.exp(1j*y_phase)
    
    if method == 'separate':
        y2=np.concatenate((np.real(y_c),np.imag(y_c)),axis=1)
    else:
        y2=np.zeros([nex,2*npts])
        for j in range(npts):
            y2[:,2*j]=np.real(y_c[:,j])
            y2[:,2*j+1]=np.imag(y_c[:,j])
    
    return(y2)

def MakeX(y,sigma_t=1e-2,sigma_f=1e-2,ext_mult=0):

    nex=y.shape[0]; npts=int(y.shape[1]/2)
    y_amp=np.sqrt(y[:,:npts]); y_phase=y[:,npts:]
    y_c=y_amp*np.exp(1j*y_phase)
    
    if ext_mult>0:
        ext_mult=2
        c=np.ones([y_c.shape[0],y_c.shape[1]*ext_mult]);
        t0=y_c[:,0]; tf=y_c[:,-1]
        yplus=c*tf[:,np.newaxis]
        yminus=c*t0[:,np.newaxis]
        y_c=np.concatenate([yminus,y_c,yplus],axis=1)
    
    power=y[:,:npts]
    spower=np.abs(np.fft.fftshift(np.fft.fft(y_c)))**2

    if ext_mult>0:
        spower=spower[:,ext_mult*npts:(ext_mult+1)*npts]

    power_t=SmearDat(power,sigma_t)
    power_s=SmearDat(spower,sigma_f)
    
    return(power_t,power_s)

def SmearDat(f,sigma,ns=30):

    m,n = f.shape
    s = np.arange(-ns,ns)
    g = np.exp(-s**2/2/sigma**2)
    g = g/np.sum(g)
    #G=np.matmul(np.ones([m,1]),g[np.newaxis,:])
    fsmear=np.zeros([m,n+2*ns-1])
    for i in range(m):
        fsmear[i,:] = signal.convolve(f[i,:],g)
        
    #t1=np.arange(n); t2=np.arange(-ns,n+ns-1); plt.plot(t2,fsmear[0,:]); plt.plot(t1,f[0,:])
        
    return fsmear

def NoiseMult(y,noise_t,noise_f,ntpts=159):

    npts = y.shape[1]; nex=y.shape[0]
    ntr = np.random.randn(nex,ntpts)*noise_t
    nfr = np.random.randn(nex,npts-ntpts)*noise_f
    ynoise = np.concatenate([y[:,:ntpts]*(1+ntr),y[:,ntpts:]*(1+nfr)],axis=1)
    return ynoise

def AugmentData(y,naug=10,shiftsize=5,amp=.05,replace=False):

    if naug>2*shiftsize+1:
        replace=True
    
    # convert to complex
    nex=y.shape[0]; npts=int(y.shape[1]/2)
    y_amp=np.sqrt(y[:,:npts]); y_phase=y[:,npts:]
    y_c=y_amp*np.exp(1j*y_phase)
    
    zero_pad = np.zeros([nex,shiftsize])
    y_pad = np.concatenate([zero_pad,y_c,zero_pad],axis=1)

    y2=np.zeros([nex*naug,npts]).astype('complex')
    for j in range(nex):
        shifti = np.random.choice(2*shiftsize+1,naug,replace=replace)-shiftsize
        for i in range(naug):
            y2_pad=np.roll(y_pad[j,:],shifti[i])
            modi = MakeRandomMod(npts,amp=amp)
            modr = MakeRandomMod(npts,amp=amp)
            y2[j*naug+i,:] = y2_pad[shiftsize:-shiftsize]*(modr+1j*modi)
            
    # convert back to phase
    y3=np.concatenate((np.real(y2),np.imag(y2)),axis=1)
    yf=Comp2Phase(y3)
    
    return(yf)

def MakeRandomMod(npts,amp=0.1):

    t = np.arange(npts)
    phi=np.random.choice(npts,3)
    s = np.sin(2*np.pi*(t+phi[0])/npts) + np.sin(4*np.pi*(t+phi[0])/npts) + np.sin(6*np.pi*(t+phi[0])/npts)
    mod=np.ones(npts)+amp*np.abs(s)
    
    return(mod)
    

def power_to_spec(A,phi,t):

    f = A*np.exp(1j*phi)
    spec = np.fft.fft(f)
    return spec

def calc_err(A,B,calc_median=False):

    npts = int(A.shape[1]/2)
    err_power = np.sum((A[:,:npts]-B[:,:npts])**2,axis=1)
    #err_phase = calc_phase_err(A[:,npts:],B[:,npts:],power=A[:,:npts])
    err_phase = np.sum(calc_sine_err(A,B),axis=1)
        
    if calc_median:
        return np.mean(err_power),np.mean(err_phase), np.median(err_power), np.median(err_phase)
    else:
        return np.mean(err_power),np.mean(err_phase)
        
        
def calc_phase_err(A,B,power=None,phase_wrap=True,power_scale=True):
    
    diff = A-B
    if phase_wrap:
        while np.max(diff) > np.pi:
            diff[diff>np.pi] = diff[diff>np.pi] - 2*np.pi
        while np.min(diff) < -np.pi:
            diff[diff<-np.pi] = diff[diff<-np.pi] + 2*np.pi

    if power_scale:
        err = np.sum((diff*power)**2,axis=1)
    else:
        err = np.sum(diff**2,axis=1)


    return err

def calc_sine_err(A,B):

    npts = int(A.shape[1]/2)
    power=A[:,:npts];
    Aphase=A[:,npts:]; Bphase=B[:,npts:]
    sine_err = np.sin((Aphase-Bphase)/2)**2*power
    return sine_err


def remove_phase_offset(phase,power):

    [m,n]=phase.shape
    new_phase=np.zeros(phase.shape)
    for j in range(m):
        k = np.where(power[j,:]==np.max(power[j,:]))[0][0]
        new_phase[j,:] = phase[j,:] - phase[j,k]

    return(new_phase)


def eval_cut(err,err_pred, thresh=80, err_percent=80):

    cut_thresh = np.percentile(err_pred,thresh)
    new_err = err[err_pred<cut_thresh]
    new_err_pred = err_pred[err_pred<cut_thresh]
    max_err = np.max(new_err)/np.max(err)
    med_err = np.median(new_err)/np.median(err)
    err_percent_err = np.percentile(new_err,err_percent)/np.percentile(err,err_percent)

    print('Max error: %0.2f, Median error: %0.2f, %d percentile error: %0.2f'
          % (max_err,med_err,err_percent,err_percent_err))


def plot_pred(pred,y,savename=None,mytitle=None,linewidth=2):
    
    #npts=int(y.shape[1]/2)
    npts=y.shape[0]
    t=np.arange(0,npts)
    
    plt.cla()
    plt.plot(t,y,'-',t,pred,'--',linewidth=linewidth);
    plt.legend(('ground truth','prediction'),loc='best')
    if mytitle is not None:
        plt.title(mytitle)
    if savename is not None:
        plt.savefig(savename)
    plt.show()


def myloss(A,B):


    return tf.reduce_mean(tf.reduce_sum(tf.square(A-B)))

def sine_loss(A,B):

    phase_weight = .3
    
    #npts = int(A.shape[1]//2)
    npts=100
    pow_err = tf.reduce_sum(tf.square(A[:,:npts]-B[:,:npts]))

    Aphase=A[:,npts:]; Bphase=B[:,npts:]
    power=A[:,:npts]
    #sine_err = KB.sum(KB.square(KB.sin((Aphase-Bphase)/2))*power)
    sine_err = tf.reduce_sum(tf.square((1-tf.cos(Aphase-Bphase))*power))
    #sine_err = KB.sum(KB.square(KB.sin((Aphase-Bphase)/2)))
    tot_err = pow_err + phase_weight*sine_err
    return tf.reduce_mean(tot_err)
    #return(KB.mean(pow_err))


def save_model(model,savefile_prefix, verbose=0, overwrite='yes'):

    modelfile = savefile_prefix + '_model.json'
    weightsfile = savefile_prefix + '_weights.weights.h5'  # Keras 3 requires the .weights.h5 suffix

    if overwrite == 'ask':
        y_or_n=input('overwrite file "' + modelfile + '" (y or n)?')
    else:
        y_or_n='y'

    if y_or_n=='y':
        json_string = model.to_json()
        with open(modelfile, 'w') as o:
            o.write(json_string)
        
        model.save_weights(weightsfile)

        if verbose:
            print('Model saved in file: %s'%modelfile)
            print('Weights saved in file: %s'%weightsfile)

    return modelfile, weightsfile

def recon_model(num_feat,num_label=None,num_neur=256//4,f_drop=0.2,f_drop2=0.2,noise=0.1,addnoise=0.):
    # create model
    if num_label is None:
        num_label=num_feat

    model = Sequential()
    model.add(GaussianDropout(noise,input_shape=(num_feat,)))
    model.add(GaussianNoise(addnoise,input_shape=(num_feat,)))
    #model.add(Dense(850, input_dim=900, kernel_initializer='normal', activation='linear'))
    model.add(Dense(num_neur*1, input_dim=num_feat, kernel_initializer='uniform', activation='relu'))
    model.add(Dropout(f_drop))
    model.add(Dense(num_neur*1, activation='relu'))
    model.add(Dropout(f_drop))
    model.add(Dense(num_neur*1, activation='relu'))
    model.add(Dropout(f_drop))
    model.add(Dense(num_neur*1, activation='relu'))
    model.add(Dropout(f_drop))
    model.add(Dense(num_neur*1, activation='relu'))
    model.add(Dropout(f_drop))
    model.add(Dense(num_neur*1, activation='relu'))
    model.add(Dropout(f_drop))
    
    #model.add(Dense(num_neur*1, activation='relu'))
    #model.add(Dropout(f_drop))
    model.add(Dense(num_label, activation='linear'))
            #sgd = SGD(lr=l, decay=1e-8, momentum=0.9, nesterov=True)
            
    return model



def recon_model_complexnn(num_feat,num_label=None,num_neur=256,f_drop=0.2,f_drop2=0.2,noise=0.1,addnoise=0.):
    # create model
    if num_label is None:
        num_label=num_feat

    num_label=int(num_label/2)
    if complexnn is None:
        raise ImportError("recon_model_complexnn requires the optional 'complexnn' package")

    model = Sequential()
    model.add(GaussianDropout(0.02,input_shape=(num_feat,)))
    model.add(GaussianNoise(addnoise,input_shape=(num_feat,)))
    #model.add(Dense(850, input_dim=900, kernel_initializer='normal', activation='linear'))
    model.add(Dense(num_neur, input_dim=num_feat, kernel_initializer='uniform', activation='relu'))
#    model.add(BatchNormalization())
    model.add(Dropout(f_drop))
    model.add(complexnn.dense.ComplexDense(num_neur, activation='relu'))
#    model.add(BatchNormalization())
    model.add(Dropout(f_drop))
    model.add(complexnn.dense.ComplexDense(num_neur, activation='relu'))
#    model.add(BatchNormalization())
#    model.add(Dropout(f_drop))
#    model.add(complexnn.dense.ComplexDense(num_neur, activation='relu'))
#    model.add(BatchNormalization())
    model.add(Dropout(f_drop))
    
    # just for complex3
#    model.add(complexnn.dense.ComplexDense(num_neur, activation='relu'))
#    model.add(Dropout(f_drop))
    
    #model.add(Dense(num_neur*1, activation='relu'))
    #model.add(Dropout(f_drop))
    model.add(complexnn.dense.ComplexDense(int(num_label), activation='linear'))
            #sgd = SGD(lr=l, decay=1e-8, momentum=0.9, nesterov=True)
            
    return model



def recon_model_cnn(num_feat=None,num_label=None,num_neur=256//4,num_filt=10,num_window=5,
                    f_drop=0.2,f_drop2=0.2,noise=0.1,addnoise=0.):
    # create model
    if num_label is None:
        num_label=num_feat

    model = Sequential()
    model.add(GaussianDropout(noise,input_shape=(num_feat,1)))
    model.add(GaussianNoise(addnoise,input_shape=(num_feat,1)))
    model.add(Conv1D(num_filt,num_window,input_shape=(num_feat,1), activation='relu'))
#    model.add(BatchNormalization())
    model.add(Conv1D(num_filt,num_window, activation='relu'))
#    model.add(BatchNormalization())
    model.add(Conv1D(num_filt,num_window, activation='relu'))

    #model.add(GlobalMaxPooling1D())
    model.add(Flatten())
    model.add(Dense(num_neur*2, activation='relu'))
    #model.add(Dropout(f_drop))
    model.add(Dense(num_neur*1, activation='relu'))
    #model.add(Dropout(f_drop))
    model.add(Dense(num_neur*2, activation='relu'))
    #model.add(Dropout(f_drop))
    model.add(Dense(num_neur*5, activation='relu'))
    model.add(Dropout(f_drop))
    model.add(Dense(num_neur*5, activation='relu'))
    model.add(Dropout(f_drop))
    model.add(Dense(num_neur*5, activation='relu'))
    model.add(Dense(num_neur*5, activation='relu'))
    
    # adding new layers
    model.add(Dense(num_neur*5, activation='relu'))
    model.add(Dense(num_neur*5, activation='relu'))
    model.add(Dense(num_neur*5, activation='relu'))
    model.add(Dropout(f_drop))
    model.add(Dense(num_neur*1, activation='relu'))
    model.add(Dense(num_neur*1, activation='relu'))
    model.add(Dense(num_neur*1, activation='relu'))
    model.add(Dropout(f_drop))
    model.add(Dense(num_neur*1, activation='relu'))
    model.add(Dense(num_neur*1, activation='relu'))
    model.add(Dense(num_neur*1, activation='relu'))
    model.add(Dropout(f_drop))


    model.add(Dense(num_neur*2, activation='relu'))
    
    #model.add(Dense(num_neur*1, activation='relu'))
    #model.add(Dropout(f_drop))
    model.add(Dense(num_label, activation='linear'))
            #sgd = SGD(lr=l, decay=1e-8, momentum=0.9, nesterov=True)
            
    return model




def calc_sample_dist(y1,y2=None,showplot=False,n=None):

    if n is None:
        n=y1.shape[1]
        
    dist_reg=np.zeros(n)
    for i in range(n):
        if y2 is None:
            yi = y1[i,:]
        else:
            yi = y2[i,:]
        y = y1.copy()
        y[i,:] = 0
        ydiff = np.abs(yi-y)
        ydist = np.sum(ydiff,axis=1)
        minj = np.where(ydist==np.min(ydist))[0][0]
        dist_reg[i] = ydist[minj]
        
#        plt.plot(ydist,'.')
        if showplot:
            plt.cla()
            print('min distance is %f at %d' % (ydist[minj],minj))
            plt.plot(ydiff[minj,:]); plt.plot(yi); plt.plot(y[minj,:],'--')
            plt.pause(3)
            

    plt.plot(dist_reg,'.')


def make_clean_dataset(y,dist_thresh=0.01):

    
    nex=y.shape[0];
    ynew=np.zeros([1,y.shape[1]])
    ynew[0,:]=y[0,:]
    yreg=np.zeros(1)
    yreg[0]=0
    for i in range(1,nex):
        
        yi = y[i,:]
        ydiff = np.abs(yi-ynew)
        if len(ydiff.shape) == 1:
            ydist = np.sum(ydiff)
        else:
            ydist = np.sum(ydiff,axis=1)
        if np.min(ydist) > dist_thresh:
            ynew=np.concatenate([ynew,y[i:i+1,:]],axis=0)
            yreg=np.concatenate([yreg,[i]],axis=0)

        if i%1000==0:
            print('finished %d shots' % i)

    return(ynew,yreg)
