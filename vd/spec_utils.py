"""Plotting and analysis helpers for the virtual-diagnostic notebooks.

Authors: Adi Hanuka, Claudio Emma
"""

import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.metrics import mean_squared_error, r2_score, explained_variance_score

# Root folder holding the (non-public) datasets; see README "Data".
DATA_DIR = os.environ.get(
    "VD_DATA_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"),
)

# np.trapz was renamed np.trapezoid in NumPy 2.0
_trapz = getattr(np, "trapezoid", None) or np.trapz


def trunc_norm(mu,sigma,ntrunc,nsamples):
    import scipy.stats as stats
    lower, upper = -ntrunc*sigma, ntrunc*sigma
    X = stats.truncnorm(
    (lower - mu) / sigma, (upper - mu) / sigma, loc=mu, scale=sigma)
    out = X.rvs(nsamples)
    return out


def fwhm(Y):
#     dz = 1.2;# um per pixel
#     X = dz*(np.arange(Y.shape[0]))
    X = get_t()
    half_max = np.max(Y) / 2.
    #find when function crosses line half_max (when sign of diff flips)
    #take the 'derivative' of signum(half_max - Y[])
    d = np.sign(half_max - np.array(Y[0:-1])) - np.sign(half_max - np.array(Y[1:]))
    #plot(X[0:len(d)],d) #if you are interested
    #find the left and right most indexes
    left_idx = np.where(d > 0)[0]
    right_idx = np.where(d < 0)[-1]
    return (X[right_idx] - X[left_idx])[0]  #return the difference (full width)

def find_uncertain(y_test,y_predict):
    #find most uncertain examples in scandata
    mse = np.array([mean_squared_error(y_test[i,:],y_predict[i,:])/mean_squared_error(y_test[i,:],0*y_test[i,:]) for i in range(y_predict.shape[0])])
    mse_ix = (np.array(mse)).argsort()[::-1]
    print('mse top 10 index',mse_ix[:12])
    r2= np.array([(r2_score(y_test[i,:],y_predict[i,:])) for i in range(y_predict.shape[0])])
    r2_ix = (np.array(r2)).argsort()
    print('r2 top 10 index',r2_ix[:12])
    return mse,mse_ix,r2,r2_ix

# Plotting functions for Neural network
# Plotting the pv data from scandata structure 
def plot_pv_data_v2(X):
    #facet
    import matplotlib.pyplot as plt
    plt.figure(figsize=(25,6));
    plt.subplot(241)
    plt.plot(X[:,2])
    plt.ylabel('L1S amp')

    plt.subplot(242)
    plt.plot(X[:,0])
    plt.ylabel('L1S phase [deg]')    

    plt.subplot(243)
    plt.plot(X[:,5])
    plt.ylabel('BC11 current [kA]')    

    plt.subplot(244)
    plt.plot(X[:,6])
    plt.ylabel('BC14 current [kA]')    

    plt.subplot(245)
    plt.plot(X[:,1])
    plt.ylabel('L2 phase [deg]')    

    plt.subplot(246)
    plt.plot(X[:,3])
    plt.ylabel('L2 amp')

    plt.subplot(247)
    plt.plot(X[:,7])
    plt.ylabel('IP current [kA]')
    
    plt.tight_layout()
    plt.show()
    
    
def plot_model_history(history):
    # first tracked metric other than the loss (e.g. 'mae'), and its validation twin
    metric = next(k for k in history.history if k != "loss" and not k.startswith("val_"))
    plt.subplot(121)
    plt.plot(history.history[metric])
    plt.plot(history.history["val_" + metric])
    plt.title("model " + metric)
    plt.ylabel(metric)
    plt.xlabel('epoch')
    plt.legend(['train', 'validation'], loc='upper left')
    
    # summarize history for loss
    plt.subplot(122)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('model loss')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend(['train', 'validation'], loc='upper left')
    plt.tight_layout()
    show_if_interactive()


def show_if_interactive():
    """Show the current figure in notebooks and interactive sessions only.

    Called during training: in a plain script, ``plt.show()`` with a GUI backend
    would block until the window is closed. There the figure is left open so the
    caller can save or show it.
    """
    if matplotlib.is_interactive():
        plt.show()
# Plotting the pv data from scandata structure 

def plot_training_data(X):
    import matplotlib.pyplot as plt
    plt.subplot(241)
    plt.plot(X[:,2])
    plt.ylabel('L1S amp')

    plt.subplot(242)
    plt.plot(X[:,0])
    plt.ylabel('L1S phase [deg]')    

    plt.subplot(243)
    plt.plot(X[:,4])
    plt.ylabel('BC11 current [kA]')    

    plt.subplot(244)
    plt.plot(X[:,5])
    plt.ylabel('BC14 current [kA]')    

    plt.subplot(245)
    plt.plot(X[:,1])
    plt.ylabel('L2 phase [deg]')    

    plt.subplot(246)
    plt.plot(X[:,3])
    plt.ylabel('L2 amp')

    plt.subplot(247)
    plt.plot(X[:,8])
    plt.ylabel('IP current [kA]')
    
    plt.tight_layout()
    plt.show()

# Plotting the predicted vs actual current profiles    
def plot_pred_vs_actual_v2(tztrain,Iz_scaled,predict_Iz):
    import matplotlib.pyplot as plt
    import numpy as np
    f,axarr = plt.subplots(2,3)
    for i in range(6):        
        ns = int(Iz_scaled[:,0].shape+Iz_scaled[:,0].shape*(0.5*(2*np.random.rand(1,1))-1));                
        curr_integral = _trapz(Iz_scaled[ns,:],x=tztrain[ns,:]*1e-15);
        conv_factor = 180e-12/curr_integral*1e-3;
        if i<3:
            axarr[0,i].plot(tztrain[ns,:],Iz_scaled[ns,:]*conv_factor,label='Actual');
            axarr[0,i].plot(tztrain[ns,:],predict_Iz[ns,:]*conv_factor,'r--',label='Predicted');

        else:
            axarr[1,i-3].plot(tztrain[ns,:],Iz_scaled[ns,:]*conv_factor,label='Actual');
            axarr[1,i-3].plot(tztrain[ns,:],predict_Iz[ns,:]*conv_factor,'r--',label='Predicted');
 
        for ax in axarr.flat:
            ax.set(xlabel='t [fs]', ylabel='Current [kA]')
    f.tight_layout()            
    plt.show()
    
#####################################################################################
class plot_lps_images:
    
    def __init__(self,lpsdata):
        self.dt = 3.1531; # Time resolution From Alberto's TCAV axis conversion [fs/pixel]
        self.dE = -0.88842;# Energy resolution [MeV/pix]
        self.x = (np.arange(lpsdata.shape[1])-np.round(lpsdata.shape[1]/2))*self.dt;
        self.y = (np.arange(lpsdata.shape[2])-np.round(lpsdata.shape[2]/2))*self.dE;
        self.X, self.Y = np.meshgrid(self.x,self.y);
        
    def calc_I_from_lps(self,lpsdata,ix):
        x = lpsdata[ix]
        Icalc = np.sum(x,axis=0) #sum over every energy
        intI = np.array(_trapz(Icalc,self.x)) #normalize that so the integral equals the charge
        Icalc *= (180)/intI #Charge is 180 pC 
        return Icalc
    
    def calc_spectrum(self,Iz):
        npad = 2**12-Iz.shape[0]  
        Iz_pad = np.pad(Iz,((0),(npad)),'constant',constant_values=0)
        spectrum = np.abs(np.fft.rfft(Iz_pad))**2 
        f=np.fft.rfftfreq(Iz_pad.shape[0],self.dt).T
#         spectrum = np.abs(np.fft.rfft(Iz))
#         f=np.fft.rfftfreq(Iz.shape[0],self.dt).T
        print(Iz.shape, Iz_pad.shape,spectrum.shape   )
        return f, spectrum
       
    def plot_lps_vs_prediction_contour(self,lps,predicted_lps,idx=None):
        if idx is not None:
            ns = idx     
        else:
            ns = int(lps.shape[2]+lps.shape[2]*(0.5*(2*np.random.rand(1,1))-1));        
        fig, (ax, ax2) = plt.subplots(1,2)
        ax.contourf(self.X,self.Y,lps[:,:,ns],cmap = plt.cm.viridis)
        ax.set_xlabel('Time [fs]')
        ax.set_ylabel('Energy Deviation [MeV]')
        ax2.contourf(self.X,self.Y,predicted_lps[:,:,ns],cmap = plt.cm.viridis)
        ax2.set_xlabel('Time [fs]')
        plt.show()
    
    def plot_lps_vs_prediction(self,lps,predicted_lps,idx=None):
        predicted_lps = predicted_lps.reshape(predicted_lps.shape[0],lps.shape[1],lps.shape[2]) #3D       
        if idx is not None:
            ns = idx     
        else:
            ns = np.random.choice(lps.shape[0]);          
        fig, (ax, ax2,ax3,ax4) = plt.subplots(1,4,figsize=(15,4))
        z1 = ax.imshow(lps[ns],extent=(self.x[0],self.x[self.x.shape[0]-1],self.y[0],self.y[self.y.shape[0]-1]),interpolation = 'none')
        ax.set_aspect(4)
        ax.set_xlabel('Time [fs]')
        ax.set_ylabel('Energy Deviation [MeV]')
        ax.set_title('shot: '+ str(ns))
#         plt.colorbar(z1,ax=ax) 
        z2 = ax2.imshow(predicted_lps[ns],extent=(self.x[0],self.x[self.x.shape[0]-1],self.y[0],self.y[self.y.shape[0]-1]),interpolation = 'none')
        ax2.set_xlabel('Time [fs]')
        ax2.set_aspect(4)
        ax2.set_title('predicted')
#         plt.colorbar(z2,ax=ax2)
        z3 = ax3.imshow(np.abs(predicted_lps[ns]-lps[ns]),extent=(self.x[0],self.x[self.x.shape[0]-1],self.y[0],self.y[self.y.shape[0]-1]),interpolation = 'none')
        ax3.set_xlabel('Time [fs]')
        ax3.set_aspect(4)        
        ax3.set_title('diff')
#         plt.colorbar(z3,ax=ax3)
        ax4.plot(self.x,self.calc_I_from_lps(lps,ns),'b',label='measured'); ax4.plot(self.x,self.calc_I_from_lps(predicted_lps,ns),'r',label='predicted')
        ax4.legend(loc = 'best',fontsize=10)
        ax4.set_xlabel('Time [fs]')
        ax4.set_ylabel('Current [kA]')
         
        plt.tight_layout()
        plt.show()
    
     
    def plot_lps_scalar_vs_spec(self,lps,lps_scalar,lps_spec,idx=None):
        lps_scalar = lps_scalar.reshape(lps_scalar.shape[0],lps.shape[1],lps.shape[2]) #3D 
        lps_spec = lps_spec.reshape(lps_spec.shape[0],lps.shape[1],lps.shape[2]) #3D 
        if idx is not None:
            ns = idx     
        else:
            ns = np.random.choice(lps.shape[0]);          
        fig, (ax, ax2,ax3,ax4) = plt.subplots(1,4,figsize=(15,4))
        z1 = ax.imshow(lps[ns],extent=(self.x[0],self.x[self.x.shape[0]-1],self.y[0],self.y[self.y.shape[0]-1]),interpolation = 'none')
        ax.set_aspect(4)
        ax.set_xlabel('Time [fs]')
        ax.set_ylabel('Energy Deviation [MeV]')
        ax.set_title('shot: '+ str(ns))
#         plt.colorbar(z1,ax=ax) 
        z2 = ax2.imshow(lps_scalar[ns],extent=(self.x[0],self.x[self.x.shape[0]-1],self.y[0],self.y[self.y.shape[0]-1]),interpolation = 'none')
        ax2.set_xlabel('Time [fs]')
        ax2.set_aspect(4)
        ax2.set_title('Scalars')
#         plt.colorbar(z2,ax=ax2)
        z3 = ax3.imshow(lps_spec[ns],extent=(self.x[0],self.x[self.x.shape[0]-1],self.y[0],self.y[self.y.shape[0]-1]),interpolation = 'none')
        ax3.set_xlabel('Time [fs]')
        ax3.set_aspect(4)        
        ax3.set_title('Spectrum')
#         plt.colorbar(z3,ax=ax3)
        ax4.plot(self.x,self.calc_I_from_lps(lps,ns),'b',label='Measured')
        ax4.plot(self.x,self.calc_I_from_lps(lps_scalar,ns),'r',label='Scalars'); 
        ax4.plot(self.x,self.calc_I_from_lps(lps_spec,ns),'g',label='Spectrum')   
        ax4.legend(loc = 'best',fontsize=10)
        ax4.set_xlabel('Time [fs]')
        ax4.set_ylabel('Current [kA]') 
        plt.tight_layout()
        plt.show()

    def plot_lps_and_current(self,lps,idx=None):
        if idx is not None:
            ns = idx     
        else:
            ns = np.random.choice(lps.shape[0]);             
        fig, (ax, ax2, ax3) = plt.subplots(1,3,figsize=(15,4))
        ax.imshow(lps[ns],extent=(self.x[0],self.x[self.x.shape[0]-1],self.y[0],self.y[self.y.shape[0]-1]),aspect = "auto")
        ax.set_xlabel('Time [fs]')
        ax.set_ylabel('Energy Deviation [MeV]')
        ax.set_title('shot: '+ str(ns))
        
        Iz = self.calc_I_from_lps(lps,ns)
        ax2.plot(self.x,Iz)
        ax2.set_xlabel('Time [fs]')
        ax2.set_ylabel('Current [kA]')
        ax2.set_aspect("auto")
        
        f, spectrum = self.calc_spectrum(Iz)
        ax3.plot(f*10**3,spectrum); ax3.set_xlabel('Frequency [THz]'); ax3.set_ylabel('Spectrum [a.u.]'); plt.yscale('log'); plt.xlim([0,60])
        plt.tight_layout()
        plt.show()
        
    def plot4paper(self,lps,lps_scalar,lps_spec,idx=None,i=0,currFlag=0):
            lps_scalar = lps_scalar.reshape(lps_scalar.shape[0],lps.shape[1],lps.shape[2]) #3D 
            lps_spec = lps_spec.reshape(lps_spec.shape[0],lps.shape[1],lps.shape[2]) #3D 
            if idx is not None:
                ns = idx     
            else:
                ns = np.random.choice(lps.shape[0]);   
            if currFlag==1:    
                fig, (ax, ax2,ax3,ax4) = plt.subplots(1,4,figsize=(15,4))
            else:
                fig, (ax, ax2,ax3) = plt.subplots(1,3,figsize=(12,4))
            z1 = ax.imshow(lps[ns],extent=(self.x[0],self.x[self.x.shape[0]-1],self.y[0],self.y[self.y.shape[0]-1]),interpolation = 'none')
            ax.set_aspect(4)
            ax.set_ylabel('Energy Deviation [MeV]')
    #         plt.colorbar(z1,ax=ax) 
            z2 = ax2.imshow(lps_scalar[ns],extent=(self.x[0],self.x[self.x.shape[0]-1],self.y[0],self.y[self.y.shape[0]-1]),interpolation = 'none')
            ax2.set_aspect(4)
    #         plt.colorbar(z2,ax=ax2)
            z3 = ax3.imshow(lps_spec[ns],extent=(self.x[0],self.x[self.x.shape[0]-1],self.y[0],self.y[self.y.shape[0]-1]),interpolation = 'none')
            ax3.set_aspect(4)        
    #         plt.colorbar(z3,ax=ax3)
            
            if currFlag==1:
                if idx!=751: 
                    ax4.plot(self.x,self.calc_I_from_lps(lps,ns),'b',label='Measured')
                ax4.plot(self.x,self.calc_I_from_lps(lps_scalar,ns),'r',label='Scalars');
                ax4.plot(self.x,self.calc_I_from_lps(lps_spec,ns),'g',label='Spectrum');  
                ax4.legend(loc = 'best',fontsize=10)
                ax4.set_ylabel('Current [kA]'); ax4.set_xlabel('Time [fs]') 
            else:
                pass
            
            if i==0: 
                ax2.set_title('Predicted - scalars')
                ax3.set_title('Predicted - spectrum')
                ax.set_title('Measured')       
            if i==2: 
                ax.set_xlabel('Time [fs]')
                ax2.set_xlabel('Time [fs]')
                ax3.set_xlabel('Time [fs]')
                
            plt.tight_layout()
            plt.savefig('2DLPS_{0}.png'.format(idx),bbox_inches='tight')
            return fig
        
    def plot4paper_comb(self,lps,lps_scalar,lps_spec,idx=[0,1,2]):
            ar=4 #aspect ratio
            lps_scalar = lps_scalar.reshape(lps_scalar.shape[0],lps.shape[1],lps.shape[2]) #3D 
            lps_spec = lps_spec.reshape(lps_spec.shape[0],lps.shape[1],lps.shape[2]) #3D 
            fig = plt.figure(figsize=(12, 12))
            grid = plt.GridSpec(3, 3)#, wspace=0.3, hspace=0.3)
            for i in range(3):
                ns =idx[i]
                ax0= plt.subplot(grid[i, 0]); plt.imshow(lps[ns],extent=(self.x[0],self.x[self.x.shape[0]-1],self.y[0],self.y[self.y.shape[0]-1]),interpolation = 'none'); ax0.set_ylabel('Energy Deviation [MeV]'); ax0.set_aspect(ar)
                ax1=plt.subplot(grid[i, 1]); plt.imshow(lps_scalar[ns],extent=(self.x[0],self.x[self.x.shape[0]-1],self.y[0],self.y[self.y.shape[0]-1]),interpolation = 'none'); ax1.set_aspect(ar)
                ax2=plt.subplot(grid[i, 2]); plt.imshow(lps_spec[ns],extent=(self.x[0],self.x[self.x.shape[0]-1],self.y[0],self.y[self.y.shape[0]-1]),interpolation = 'none'); ax2.set_aspect(ar)
                if i ==0:
                    ax1.set_title('Predicted - scalars')
                    ax2.set_title('Predicted - spectrum')
                    ax0.set_title('Measured') 
                if i==2:
                    ax0.set_xlabel('Time [fs]')
                    ax1.set_xlabel('Time [fs]')
                    ax2.set_xlabel('Time [fs]')
            plt.tight_layout()
            plt.savefig('Plots/2DLPS_comb.png',bbox_inches='tight')
            return fig
        
    def plot4paper_comb_spec(self,lps,lps_scalar,lps_spec,idx=[0,1,2]):
            ar=4 #aspect ratio
            lps_scalar = lps_scalar.reshape(lps_scalar.shape[0],lps.shape[1],lps.shape[2]) #3D 
            lps_spec = lps_spec.reshape(lps_spec.shape[0],lps.shape[1],lps.shape[2]) #3D 
            fig = plt.figure(figsize=(16, 12))
            grid = plt.GridSpec(3, 4)#, wspace=0.3, hspace=0.3)
            for i in range(3):
                ns =idx[i]
                ax3= plt.subplot(grid[i, 0]); plt.imshow(lps[ns],extent=(self.x[0],self.x[self.x.shape[0]-1],self.y[0],self.y[self.y.shape[0]-1]),interpolation = 'none'); ax3.set_ylabel('Energy Deviation [MeV]'); ax3.set_aspect(ar)
                ax2=plt.subplot(grid[i, 1]); plt.imshow(lps_scalar[ns],extent=(self.x[0],self.x[self.x.shape[0]-1],self.y[0],self.y[self.y.shape[0]-1]),interpolation = 'none'); ax2.set_aspect(ar)
                ax1=plt.subplot(grid[i, 2]); plt.imshow(lps_spec[ns],extent=(self.x[0],self.x[self.x.shape[0]-1],self.y[0],self.y[self.y.shape[0]-1]),interpolation = 'none'); ax1.set_aspect(ar)
                ax0=plt.subplot(grid[i, 3]); 
                Iz = self.calc_I_from_lps(lps,ns)
                f, spectrum = self.calc_spectrum(Iz)
                ax0.plot(f[:750]*10**3,spectrum[:750]);  plt.xlim([0,60]); plt.yscale('log');
                ax0.set_aspect(ar); ax0.set_ylabel('Spectrum [a.u.]'); 
                if i ==0:
                    ax2.set_title('Scalar VD - Predicted')
                    ax1.set_title('Spectral VD - Predicted')
                    ax3.set_title('Measured') 
                    ax0.set_title('Spectral VD - Input') 
                if i==2:
                    ax3.set_xlabel('Time [fs]')
                    ax1.set_xlabel('Time [fs]')
                    ax2.set_xlabel('Time [fs]')
                    ax0.set_xlabel('Frequency [THz]')
            plt.tight_layout()
            plt.savefig('Plots/2DLPS_comb_including_spectra.png',bbox_inches='tight')
            return fig

#     def plot_lps_and_current_w_prediction(self,lps,predicted_lps,tz,Iz,predict_Iz):
#         ns = int(lps.shape[2]+lps.shape[2]*(0.5*(2*np.random.rand(1,1))-1));        
#         fig, (ax, ax2, ax3) = plt.subplots(1,3,figsize=(10,3))
#         ax.imshow(lps[:,:,ns],extent=(self.x[0],self.x[self.x.shape[0]-1],self.y[0],self.y[self.y.shape[0]-1]),aspect = "auto")
#         ax.set_xlabel('Time [fs]')
#         ax.set_ylabel('Energy Deviation [MeV]')
#         ax3.plot(tztrain[ns,:],Iz_scaled[ns,:]*conv_factor,label='XTCAV')
#         ax3.plot(tztrain[ns,:],predict_Iz[ns,:]*conv_factor,label='Predicted')
#         ax3.set_xlabel('Time [fs]')
#         ax3.set_ylabel('Current [kA]')
#         ax2.set_aspect("auto")
#         ax2.imshow(predicted_lps[ns],extent=(x[0],x[x.shape[0]-1],y[0],y[y.shape[0]-1]),aspect = "auto")
#         ax2.set_xlabel('Time [fs]')
#         ax2.set_aspect("auto")
#         plt.show()


#####################################################################################
#FACET2 stuff
def plot_2bunch_prediction_vs_lucretia(curprof,predicted_curprof_mean,Imax,predicted_curprof_std=None,nrow=1,ncol=4, rnd=True):
    dz = 0.1744;# um per pixel
    tvector = dz*(np.arange(curprof.shape[1]))

    fig, axes = plt.subplots(nrow,ncol, sharex=True, sharey=True,figsize=(25,5))

    for i, ax in enumerate(axes.flatten()):
        if rnd:
            ns = np.random.randint(0,curprof.shape[0]) 
        else:
            ns = i
        ax.plot(tvector,curprof[ns,:]*Imax,label='Simulation');
        ax.plot(tvector,predicted_curprof_mean[ns,:]* Imax,'r--',label='Neural Net');
        if predicted_curprof_std is not None:
            ax.fill_between(tvector,(predicted_curprof_mean[ns,:]+predicted_curprof_std[ns,:])* Imax,(predicted_curprof_mean[ns,:]-predicted_curprof_std[ns,:])* Imax,facecolor='red', alpha=0.5,label=r'2$\sigma$')
        ax.set_xlabel('z [um]')
        ax.set_ylabel('I [kA]')
        ax.legend()
#     plt.tight_layout()
    plt.show()
    
def plot_2bunch_prediction_vs_lucretia_vs_spec(curprof,predicted_curprof_mean,Imax,predicted_curprof_mean_spec,predicted_curprof_std=None,predicted_curprof_std_spec=None,nrow=1,ncol=4, rnd=True, idx=None):
    dz = 0.1744;# um per pixel
    tvector = dz*(np.arange(curprof.shape[1]))
    rndint = np.random.choice(range(curprof.shape[0]), nrow*ncol, replace=False)

    fig, axes = plt.subplots(nrow,ncol, sharex=True, sharey=True,figsize=(25,5))

    for i, ax in enumerate(axes.flatten()):
        if idx is not None:
            ns = idx[i]     
        elif rnd:
#             ns = np.random.randint(0,curprof.shape[0]) 
            ns = rndint[i]
        else:
            ns = i
        ax.plot(tvector,curprof[ns,:]*Imax,label='Simulation');
        ax.plot(tvector,predicted_curprof_mean[ns,:]* Imax,'r--',label='Neural Net - scandata');
        ax.plot(tvector,predicted_curprof_mean_spec[ns,:]* Imax,'g--',label='Neural Net - spectrum');
        if predicted_curprof_std is not None:
            ax.fill_between(tvector,(predicted_curprof_mean[ns,:]+predicted_curprof_std[ns,:])* Imax,(predicted_curprof_mean[ns,:]-predicted_curprof_std[ns,:])* Imax,facecolor='red', alpha=0.5,label=r'2$\sigma$')
            ax.fill_between(tvector,(predicted_curprof_mean_spec[ns,:]+predicted_curprof_std_spec[ns,:])* Imax,(predicted_curprof_mean_spec[ns,:]-predicted_curprof_std_spec[ns,:])* Imax,facecolor='green', alpha=0.5,label=r'2$\sigma$')
        ax.set_xlabel('z [um]')
        ax.set_ylabel('I [kA]')
        ax.legend(fontsize=12)
#     plt.tight_layout()
    plt.show()

def nn_vs_lucretia_goodness_of_fit(Iz_test_scaled,predict_Iz_test,Izmax):    
    pkI_test = np.amax(Iz_test_scaled*Izmax,axis=1);
    ind = np.argsort(pkI_test);
    pkI_sorted = np.amax(Iz_test_scaled[ind]*Izmax,axis=1);
    nn_pkI_sorted = np.amax(predict_Iz_test[ind]*Izmax,axis=1);
    plt.plot(pkI_sorted)
    plt.plot(nn_pkI_sorted,alpha=0.4)
    #plt.plot(np.sort(np.amax(Iz_test_scaled*np.max(Iz),axis=1)))
    plt.xlabel('Shot number')
    plt.ylabel('Peak current [kA]')
    plt.show()
    
def plot_Iz_vs_VDscaler_vs_spec_facet2(curprof,predicted_curprof_mean,Imax,predicted_curprof_mean_spec,predicted_curprof_std=None,predicted_curprof_std_spec=None,nrow=1,ncol=4, rnd=True, idx=None):
    dz = 0.1744;# um per pixel
    tvector = dz*(np.arange(curprof.shape[1]))
    rndint = np.random.choice(range(curprof.shape[0]), nrow*ncol, replace=False)

    fig, axes = plt.subplots(nrow,ncol, sharex=True, sharey=True,figsize=(25,5))

    for i, ax in enumerate(axes.flatten()):
        if idx is not None:
            ns = idx[i]     
        elif rnd:
#             ns = np.random.randint(0,curprof.shape[0]) 
            ns = rndint[i]
        else:
            ns = i
        ax.plot(tvector,curprof[ns,:]*Imax,label='Simulation');
        ax.plot(tvector,predicted_curprof_mean[ns,:]* Imax,'r--',label='Neural Net - scandata');
        ax.plot(tvector,predicted_curprof_mean_spec[ns,:]* Imax,'g--',label='Neural Net - spectrum');
        if predicted_curprof_std is not None:
            ax.fill_between(tvector,(predicted_curprof_mean[ns,:]+predicted_curprof_std[ns,:])* Imax,(predicted_curprof_mean[ns,:]-predicted_curprof_std[ns,:])* Imax,facecolor='red', alpha=0.5,label=r'2$\sigma$')
            ax.fill_between(tvector,(predicted_curprof_mean_spec[ns,:]+predicted_curprof_std_spec[ns,:])* Imax,(predicted_curprof_mean_spec[ns,:]-predicted_curprof_std_spec[ns,:])* Imax,facecolor='green', alpha=0.5,label=r'2$\sigma$')
        ax.set_xlabel('z [um]')
        ax.set_ylabel('I [kA]')
        ax.legend(fontsize=12)
#     plt.tight_layout()
    plt.show()

###########################################################################LCLS
def get_t():
    path = os.path.join(DATA_DIR, "LCLS", "LCLS_HXR_05_16_2018_MD", "tprofile.mat")
    tprofile = sio.loadmat(path, squeeze_me=True)
    tz = tprofile['tprofile'][0]
    return tz

def plot_Iz_vs_VDscaler_vs_spec(curprof,predicted_curprof_mean,Imax,predicted_curprof_mean_spec,predicted_curprof_std=None,predicted_curprof_std_spec=None,nrow=1,ncol=4, rnd=True, idx=None):
#     dz = 1.2;# um per pixel
#     tvector = dz*(np.arange(curprof.shape[1]))
    tvector = get_t()
    rndint = np.random.choice(range(curprof.shape[0]), nrow*ncol, replace=False)

    fig, axes = plt.subplots(nrow,ncol, sharex=True, sharey=True,figsize=(25,5))

    for i, ax in enumerate(axes.flatten()):
        if idx is not None:
            ns = idx[i]     
        elif rnd:
#             ns = np.random.randint(0,curprof.shape[0]) 
            ns = rndint[i]
        else:
            ns = i
        ax.plot(tvector,curprof[ns,:]*Imax,label='Measured');
        ax.plot(tvector,predicted_curprof_mean[ns,:]* Imax,'r--',label='NN - scandata');
        ax.plot(tvector,predicted_curprof_mean_spec[ns,:]* Imax,'g--',label='NN - spectrum');
        if predicted_curprof_std is not None:
            ax.fill_between(tvector,(predicted_curprof_mean[ns,:]+predicted_curprof_std[ns,:])* Imax,(predicted_curprof_mean[ns,:]-predicted_curprof_std[ns,:])* Imax,facecolor='red', alpha=0.3,label=r'2$\sigma$')
        if predicted_curprof_std_spec is not None:
            ax.fill_between(tvector,(predicted_curprof_mean_spec[ns,:]+predicted_curprof_std_spec[ns,:])* Imax,(predicted_curprof_mean_spec[ns,:]-predicted_curprof_std_spec[ns,:])* Imax,facecolor='green', alpha=0.3,label=r'2$\sigma$')
        ax.set_xlabel('t [fs]')
        ax.set_title(ns)
    axes[0].set_ylabel('I [kA]')
    axes[-1].legend(fontsize=12)
    
#     plt.tight_layout()
    plt.show()
    

def plot_Iz_vs_VDscaler_vs_spec_vs_all(curprof,predicted_curprof_mean,Imax,predicted_curprof_mean_spec,predicted_curprof_mean_all,predicted_curprof_std=None,predicted_curprof_std_spec=None,nrow=1,ncol=4, rnd=True, idx=None):
#     dz = 1.2;# um per pixel
#     tvector = dz*(np.arange(curprof.shape[1]))
    tvector = get_t()
    rndint = np.random.choice(range(curprof.shape[0]), nrow*ncol, replace=False)

    fig, axes = plt.subplots(nrow,ncol, sharex=True, sharey=True,figsize=(25,5))

    for i, ax in enumerate(axes.flatten()):
        if idx is not None:
            ns = idx[i]     
        elif rnd:
#             ns = np.random.randint(0,curprof.shape[0]) 
            ns = rndint[i]
        else:
            ns = i
        ax.plot(tvector,curprof[ns,:]*Imax,label='Measured');
        ax.plot(tvector,predicted_curprof_mean[ns,:]* Imax,'r--',label='NN - scandata');
        ax.plot(tvector,predicted_curprof_mean_spec[ns,:]* Imax,'g--',label='NN - spectrum');
        ax.plot(tvector,predicted_curprof_mean_all[ns,:]* Imax,'k:',label='NN - all');
               
        if predicted_curprof_std is not None:
            ax.fill_between(tvector,(predicted_curprof_mean[ns,:]+predicted_curprof_std[ns,:])* Imax,(predicted_curprof_mean[ns,:]-predicted_curprof_std[ns,:])* Imax,facecolor='red', alpha=0.3,label=r'2$\sigma$')
        if predicted_curprof_std_spec is not None:
            ax.fill_between(tvector,(predicted_curprof_mean_spec[ns,:]+predicted_curprof_std_spec[ns,:])* Imax,(predicted_curprof_mean_spec[ns,:]-predicted_curprof_std_spec[ns,:])* Imax,facecolor='green', alpha=0.3,label=r'2$\sigma$')
        ax.set_xlabel('t [fs]')
        ax.set_title(ns)
    axes[0].set_ylabel('I [kA]')
    axes[-1].legend(fontsize=12)
    
#     plt.tight_layout()
    plt.show()
    
    
def plot_Iz_vs_VDprediction(curprof,predicted_curprof_mean,Imax,predicted_curprof_std=None,tz=None,nrow=1,ncol=4, rnd=True, idx=None, label='spectrum'):
    if tz is None:
        tvector = get_t()
    rndint = np.random.choice(range(curprof.shape[0]), nrow*ncol, replace=False)

    fig, axes = plt.subplots(nrow,ncol, sharex=True, sharey=True,figsize=(25,5))

    for i, ax in enumerate(axes.flatten()):
        if idx is not None:
            ns = idx[i]     
        elif rnd:
#             ns = np.random.randint(0,curprof.shape[0]) 
            ns = rndint[i]
        else:
            ns = i
        try: 
            if tz.shape[1] is not None:
                tvector = tz[ns,:]
        except:
            tvector=tz
        ax.plot(tvector,curprof[ns,:]*Imax,label='Measured');
        if label=='spectrum':
            c='green'; 
        elif label=='scalar':
            c='red'
        ax.plot(tvector,predicted_curprof_mean[ns,:]* Imax,'--',color=c,label='NN - '+label);
        if predicted_curprof_std is not None:
            tvector=np.array(tvector).astype(np.float64)
            yu=(predicted_curprof_mean[ns,:]+predicted_curprof_std[ns,:])*Imax
            yd=(predicted_curprof_mean[ns,:]-predicted_curprof_std[ns,:])*Imax
            yu=yu[~np.isnan(tvector)]
            yd=yd[~np.isnan(tvector)]
            tvector=tvector[~np.isnan(tvector)]
            ax.fill_between(tvector,yu,yd,facecolor=c, alpha=0.3,label=r'2$\sigma$')
        ax.set_xlabel('Time [fs]')
        ax.set_title('Shot: '+ str(ns))
    axes[0].set_ylabel('Current [kA]')
    axes[-1].legend(fontsize=12)
#     plt.tight_layout()
    plt.show()


def plot_Iz_vs_VDprediction_vs_MC(curprof,predicted_curprof_mean,mc_mean,Imax,predicted_curprof_std=None,tz=None, nrow=1,ncol=4, rnd=True, idx=None):
    if tz is None:
        tvector = get_t()
    rndint = np.random.choice(range(curprof.shape[0]), nrow*ncol, replace=False)

    fig, axes = plt.subplots(nrow,ncol, sharex=True, sharey=True,figsize=(25,5))

    for i, ax in enumerate(axes.flatten()):
        if idx is not None:
            ns = idx[i]     
        elif rnd:
#             ns = np.random.randint(0,curprof.shape[0]) 
            ns = rndint[i]
        else:
            ns = i
        if tz is not None:
            tvector = tz[ns,:]
        ax.plot(tvector,curprof[ns,:]*Imax,label='Measured');
        ax.plot(tvector,predicted_curprof_mean[ns,:]* Imax,'r--',label='NN');
        ax.plot(tvector,mc_mean[ns,:]* Imax,'k-.',label='NN-MC');
        if predicted_curprof_std is not None:
            ax.fill_between(tvector,(mc_mean[ns,:]+predicted_curprof_std[ns,:])* Imax,(mc_mean[ns,:]-predicted_curprof_std[ns,:])* Imax,facecolor='black', alpha=0.3,label=r'2$\sigma$')
        ax.set_xlabel('t [fs]')
        ax.set_title(ns)
    axes[0].set_ylabel('I [kA]')
    axes[-1].legend(fontsize=12)
#     plt.tight_layout()
    plt.show()







def plot_bad_shots_vs_Iz(x_test,mse,r2,Imax,msetresh=0.1,r2tresh=0.8):
    plt.figure(figsize=(15,4));
    plt.subplot(131);
    plt.plot(x_test[:,4]*1e-3,Imax,'.b',alpha=0.3,label='All shots');
    plt.plot(x_test[mse>msetresh,4]*1e-3,Imax[mse>msetresh],'*k',label='bad shots - mse');
    plt.plot(x_test[r2<r2tresh,4]*1e-3,Imax[r2<r2tresh],'.r',label='bad shots - r2');
    plt.legend(fontsize=8); plt.xlabel('BC2 I_pk [kA]'); plt.ylabel('Iz,max [kA]');  plt.title('bad shots - r2:'+str(np.sum(r2<r2tresh))+', mse:'+str(np.sum(mse>msetresh)))

    plt.subplot(132);
    plt.plot(mse,Imax,'.b',alpha=0.3,label=''); 
    plt.plot(mse[mse>msetresh],Imax[mse>msetresh],'.m',label='bad shots');
    plt.legend(fontsize=8); plt.xlabel('mse'); plt.ylabel('Iz,max [kA]'); plt.title('bad shots: '+str(np.sum(mse>msetresh)))

    plt.subplot(133);
    plt.plot(r2,Imax,'.b',alpha=0.3,label=''); 
    plt.plot((r2[r2<r2tresh]),Imax[r2<r2tresh],'.m',label='bad shots ');
    plt.legend(fontsize=8); plt.xlabel('r2 score'); plt.ylabel('Iz,max [kA]'); plt.title('bad shots: '+str(np.sum(r2<r2tresh)))

    plt.tight_layout(); plt.show();