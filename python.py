import numpy as np, json, os
QF=float(os.environ.get('QF','0.0016'));PB=float(os.environ.get('PB','300'))
from scipy.signal import welch, iirnotch, lfilter, butter, filtfilt
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":8,"axes.grid":True,"grid.alpha":.3,"figure.dpi":200})
rng=np.random.default_rng(7)
fs=1000.; f0=75.; w0=2*np.pi*f0
Rs,Rp,Cp=10e3,200e3,20e-9
Zf=lambda f: Rs+Rp/(1+1j*2*np.pi*f*Rp*Cp)
Z0=Zf(f0); I0=2e-9
A0=I0*Z0*1e6            # complex probe voltage amplitude in uV
print("Z0",Z0,abs(Z0),np.degrees(np.angle(Z0)),"V0 uV",abs(A0))
# EEG PSD model (one-sided uV^2/Hz)
def S_eeg_shape(f):
    f=np.asarray(f,float); s=np.zeros_like(f); m=f>=0.5
    s[m]=f[m]**-1.5/(1+(f[m]/100)**4)+0.02*np.exp(-((f[m]-10)/1.5)**2)*0+0.0
    s[m]+=3e-3*np.exp(-((f[m]-10)/1.5)**2)*1.0
    return s
ff=np.linspace(0.5,100,200000); P=np.trapezoid(S_eeg_shape(ff),ff)
S1=15.**2/P
S_eeg=lambda f: S1*S_eeg_shape(f)
Gamp=0.1**2
Gn=lambda f: S_eeg(f)+Gamp
print("G_n(75)=",Gn(np.array([75.]))[0],"uV^2/Hz")
def gen_eeg(N):
    w=rng.standard_normal(N); X=np.fft.rfft(w); f=np.fft.rfftfreq(N,1/fs)
    return np.fft.irfft(X*np.sqrt(S_eeg(f)*fs/2),N)
def amp(N): return rng.standard_normal(N)*np.sqrt(Gamp*fs/2)
# ---------- Sim 1: noise formula validation ----------
Ns=1200*int(fs); t=np.arange(Ns)/fs
x=np.real(A0*np.exp(1j*w0*t))+gen_eeg(Ns)+amp(Ns)
y=2*x*np.exp(-1j*w0*t)
G75=Gn(np.array([75.]))[0]
rows=[]
for T in [0.04,0.2,0.4,1.0,2.0,4.0]:
    n=int(T*fs); yb=y[:len(y)//n*n].reshape(-1,n).mean(1)
    sig_c=np.sqrt(G75/T)         # per-component std (uV), local-white theory
    # numerical theory with true PSD
    fg=np.arange(-300,300,0.005); H2=np.sinc(fg*T)**2
    var_c=0.5*2*np.trapezoid(S_eeg(np.abs(fg+f0))*H2+Gamp*H2,fg)  # per comp = complex/2
    mag=np.abs(yb); ph=np.angle(yb)-np.angle(A0)
    rows.append(dict(T=T,B=1/(2*T),theory_rel=100*sig_c/abs(A0),num_rel=100*np.sqrt(var_c)/abs(A0),
        sim_mag=100*np.std(mag)/abs(A0),sim_ph=np.std(ph)*1e3,theory_ph=1e3*sig_c/abs(A0),
        snr_dB=10*np.log10(abs(A0)**2/(2*sig_c**2))))
    print(rows[-1])
json.dump(rows,open("sim1.json","w"))
# wideband SNR for gain statement
sig_tot=np.sqrt(15.**2+Gamp*500)
snr_in=10*np.log10((abs(A0)**2/2)/sig_tot**2)
print("input SNR wideband dB",snr_in,"sigma_tot",sig_tot)
# PSD figure data
fw,Pw=welch(x,fs,nperseg=4096)
# ---------- Sim 2/3: motion, EMG burst, mains ----------
Tt=120; N=int(Tt*fs); t=np.arange(N)/fs
m=np.zeros(N)
m+=np.where(t>=40,0.25*np.exp(-(t-40)/3),0)
m+=np.where((t>=85)&(t<100),0.05*np.sin(2*np.pi*1.2*(t-85)),0)
A=A0*(1+m)
eeg=gen_eeg(N); wn=amp(N)
mains=100*np.cos(2*np.pi*50*t+1.0)+30*np.cos(2*np.pi*150*t+0.3)
Gb=31.6*G75
emg=np.where((t>=60)&(t<66),1.0,0.0)*rng.standard_normal(N)*np.sqrt((Gb-G75)*fs/2)
probe=np.real(A*np.exp(1j*w0*t))
x=probe+eeg+wn+mains+emg
y=2*x*np.exp(-1j*w0*t)
Tb=0.04; nb=int(Tb*fs)
yk=y.reshape(-1,nb).mean(1); tk=(np.arange(len(yk))+0.5)*Tb
Atrue=A.reshape(-1,nb).mean(1)
# reference (noise-floor) channels at 62.5 and 87.5 Hz, 80 ms blocks
pref=[]
for fr in (62.5,87.5):
    yr=2*x*np.exp(-1j*2*np.pi*fr*t); pref.append(np.abs(yr.reshape(-1,80).mean(1))**2)
pref=np.mean(pref,0)               # E|y_ref|^2 = 2G/0.08
Rk_raw=2*np.repeat(pref,2)[:len(yk)]   # -> complex var of 40ms main estimate
Rk=np.zeros_like(Rk_raw); r=2*2*G75/Tb/2*0+ (2*G75/Tb)
for i,v in enumerate(Rk_raw): r=0.85*r+0.15*v; Rk[i]=r
Rnom=2*G75/Tb
# fixed causal boxcars
def causal_ma(z,n):
    c=np.cumsum(np.r_[0,z]); out=np.empty_like(z)
    for i in range(len(z)): a=max(0,i+1-n); out[i]=(c[i+1]-c[a])/(i+1-a)
    return out
A_T2=causal_ma(yk,50); A_T02=causal_ma(yk,5)
# adaptive Kalman
q=QF*Rnom; a=yk[0]; Pk=400.; hit=0
A_kf=np.zeros_like(yk); nflag=[]
for i in range(len(yk)):
    Pp=Pk+q; e=yk[i]-a; S=Pp+Rk[i]; nis=abs(e)**2/S
    hit=hit+1 if nis>9 else 0
    if hit>=2: Pp=max(Pp,PB); S=Pp+Rk[i]; nflag.append(tk[i])
    K=Pp/S; a=a+K*e; Pk=(1-K)*Pp; A_kf[i]=a
def rel(est,lo,hi):
    s=(tk>=lo)&(tk<hi); return 100*np.sqrt(np.mean(np.abs(est[s]-Atrue[s])**2))/abs(A0)
segs={"Stationary (5--38 s)":(5,38),"Motion step (40--48 s)":(40,48),"Motion step, excl. first 0.2 s":(40.2,48),"EMG burst (60--66 s)":(60,66),"Gait 1.2 Hz (88--100 s)":(88,100),"Whole record (5--120 s)":(5,120)}
tab={}
for k,(lo,hi) in segs.items():
    tab[k]=[rel(A_T2,lo,hi),rel(A_T02,lo,hi),rel(A_kf,lo,hi)]
    print(k,tab[k])
json.dump(tab,open("sim2.json","w"))
# mains leakage demo: box T=0.5 vs 0.52 vs 1.0 on stationary seg using EEG-free signal
tt=np.arange(int(10*fs))/fs; xm=np.real(A0*np.exp(1j*w0*tt))+100*np.cos(2*np.pi*50*tt+1.0)
ym=2*xm*np.exp(-1j*w0*tt); leak={}
for T in [0.5,0.52,1.0]:
    n=int(round(T*fs)); c=np.cumsum(np.r_[0,ym]); z=(c[n:]-c[:-n])/n
    leak[T]=100*np.max(np.abs(np.abs(z)-abs(A0)))/abs(A0)
print("mains leak",leak); json.dump({str(k):v for k,v in leak.items()},open("leak.json","w"))
# ---- probe cancellation vs notch ----
clean_truth=eeg+wn
bp=butter(4,[70,80],"bandpass",fs=fs,output="sos")
from scipy.signal import sosfiltfilt
def band_err(xc,lo,hi):
    d=sosfiltfilt(bp,xc-clean_truth); s=slice(int(lo*fs),int(hi*fs)); return np.sqrt(np.mean(d[s]**2))
x_use=probe+eeg+wn            # isolate probe-leakage issue (no mains/EMG)
def notch(xx,Q):
    b,a_=iirnotch(f0,Q,fs); return lfilter(b,a_,xx)
# canceller from Kalman estimate (recompute on x_use, no EMG) -> use A_kf approx; recompute quickly
y2=(2*x_use*np.exp(-1j*w0*t)).reshape(-1,nb).mean(1)
a=y2[0];Pk=400.;A_kf2=np.zeros_like(y2);hit=0;fl=np.zeros(len(y2),bool)
for i in range(len(y2)):
    Pp=Pk+q;e=y2[i]-a;S=Pp+Rnom;hit=hit+1 if abs(e)**2/S>9 else 0
    if hit>=2: Pp=max(Pp,PB);S=Pp+Rnom;fl[i]=True
    K=Pp/S;a=a+K*e;Pk=(1-K)*Pp;A_kf2[i]=a
# one-block-lag compensation not applied (causal)
Ah=np.repeat(A_kf2,nb)[:N]; xc=x_use-np.real(Ah*np.exp(1j*w0*t))
Ah2=np.repeat(causal_ma(y2,50),nb)[:N]; xc2=x_use-np.real(Ah2*np.exp(1j*w0*t))
fl_s=np.convolve(fl.astype(float),np.ones(75),"full")[:len(fl)]>0   # hold 3 s after flag
flN=np.repeat(fl_s,nb)[:N]; xh=np.where(flN,notch(x_use,30),xc)
cres={}
for name,xx in [("Raw (no removal)",x_use),("Notch Q=30 (2.5 Hz)",notch(x_use,30)),("Notch Q=150 (0.5 Hz)",notch(x_use,150)),
                ("Coherent cancel, fixed $T{=}2$ s",xc2),("Coherent cancel, Kalman",xc),("Hybrid (cancel; notch when flagged)",xh)]:
    cres[name]=[band_err(xx,10,35),band_err(xx,41,46)]
    print(name,cres[name])
json.dump(cres,open("cancel.json","w"))
# ---------- Figures ----------
fig,ax=plt.subplots(1,2,figsize=(7.2,2.5))
ax[0].semilogy(fw,Pw,lw=.8,color="C0"); ax[0].set_xlim(0,200); ax[0].set_ylim(1e-3,1e6)
ax[0].axvspan(f0-1,f0+1,color="C3",alpha=.25)
ax[0].annotate("probe $f_0$=75 Hz",(f0,2e4),(100,1e5),arrowprops=dict(arrowstyle="->"),fontsize=7)
ax[0].annotate("mains 50/150 Hz",(50,3e4),(100,2e3),arrowprops=dict(arrowstyle="->"),fontsize=7)
ax[0].set_xlabel("Frequency (Hz)"); ax[0].set_ylabel(r"PSD ($\mu$V$^2$/Hz)"); ax[0].set_title("(a) Measured $x(t)$ spectrum (shaded: lock-in passband)",fontsize=8)
Ts=np.array([r["T"] for r in rows])
ax[1].loglog(Ts,[r["theory_rel"] for r in rows],"k-",label=r"theory $\sqrt{G_n/T}/|A|$")
ax[1].loglog(Ts,[r["sim_mag"] for r in rows],"o",label=r"sim. $\sigma_{|Z|}/|Z|$")
ax[1].loglog(Ts,[r["sim_ph"]/10 for r in rows],"s",mfc="none",label=r"sim. $\sigma_{\angle Z}$ (rad$\times$100)")
ax[1].set_xlabel("Integration time $T$ (s)"); ax[1].set_ylabel("Relative error (%)"); ax[1].legend(fontsize=6.5); ax[1].set_title("(b) Estimate error vs $T$",fontsize=8)
plt.tight_layout(); plt.savefig("fig1.png"); plt.close()
fig,ax=plt.subplots(1,2,figsize=(7.2,2.7),gridspec_kw={"width_ratios":[1.6,1]})
ax[0].plot(tk,np.abs(Atrue)/abs(A0),"k",lw=1.2,label="true")
ax[0].plot(tk,np.abs(A_T2)/abs(A0),lw=.8,label="fixed $T$=2 s")
ax[0].plot(tk,np.abs(A_T02)/abs(A0),lw=.5,alpha=.7,label="fixed $T$=0.2 s")
ax[0].plot(tk,np.abs(A_kf)/abs(A0),"C3",lw=.9,label="adaptive Kalman")
ax[0].axvspan(60,66,color="gray",alpha=.2); ax[0].text(60.3,1.33,"EMG burst",fontsize=6.5)
ax[0].text(41,1.33,"motion step",fontsize=6.5); ax[0].text(86,1.33,"gait 1.2 Hz",fontsize=6.5)
ax[0].set_ylim(0.8,1.42); ax[0].set_xlim(20,110); ax[0].set_xlabel("Time (s)"); ax[0].set_ylabel(r"$|Z|/|Z_0|$"); ax[0].legend(fontsize=6,ncol=2,loc="lower right"); ax[0].set_title("(a) ETI magnitude tracking",fontsize=8)
s=slice(int(5*fs),int(35*fs))
def psd(xx): return welch(xx[s],fs,nperseg=4096)
for xx,lab,st in [(clean_truth,"EEG ground truth",dict(color="k",lw=1.3)),(x_use,"raw (probe leaks)",dict(color="C0",lw=.7)),
                  (notch(x_use,30),"notch Q=30",dict(color="C1",lw=.9)),(xc2,"coherent cancel",dict(color="C3",lw=.9,ls="--"))]:
    f_,p_=psd(xx); ax[1].semilogy(f_,p_,label=lab,**st)
ax[1].set_xlim(65,85); ax[1].set_ylim(1e-3,1e3); ax[1].set_xlabel("Frequency (Hz)"); ax[1].set_ylabel(r"PSD ($\mu$V$^2$/Hz)"); ax[1].legend(fontsize=6); ax[1].set_title("(b) EEG channel near $f_0$",fontsize=8)
plt.tight_layout(); plt.savefig("fig2.png"); plt.close()
print("sizes ok")