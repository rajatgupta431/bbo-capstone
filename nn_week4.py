import os, warnings; os.environ['TF_CPP_MIN_LOG_LEVEL']='3'; warnings.filterwarnings("ignore")
import numpy as np, importlib.util, tensorflow as tf
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score, KFold
from sklearn.metrics import r2_score
spec=importlib.util.spec_from_file_location("b","bbo_week4.py"); b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
tf.random.set_seed(0)
def make(d):
    return tf.keras.Sequential([tf.keras.Input((d,)),tf.keras.layers.Dense(32,activation="tanh"),tf.keras.layers.Dense(32,activation="tanh"),tf.keras.layers.Dense(1)])
def train(X,yz,seed,epochs=1500):
    tf.random.set_seed(seed); m=make(X.shape[1]); opt=tf.keras.optimizers.Adam(0.01)
    Xt=tf.constant(X,tf.float32); yt=tf.constant(yz[:,None],tf.float32)
    @tf.function
    def step():
        with tf.GradientTape() as t:
            loss=tf.reduce_mean((m(Xt)-yt)**2)+1e-3*tf.add_n([tf.reduce_sum(w**2) for w in m.trainable_weights if len(w.shape)==2])
        g=t.gradient(loss,m.trainable_weights); opt.apply_gradients(zip(g,m.trainable_weights)); return loss
    for _ in range(epochs): step()
    return m
def ens_fit(X,yz,n=5): return [train(X,yz,s) for s in range(n)]
def ens_pred(ms,Z): return np.mean([m(tf.constant(Z,tf.float32)).numpy().ravel() for m in ms],0), np.std([m(tf.constant(Z,tf.float32)).numpy().ravel() for m in ms],0)
def ens_grad(ms,x):
    xt=tf.Variable(x[None].astype(np.float32)); gs=[]
    for m in ms:
        with tf.GradientTape() as t: out=m(xt)
        gs.append(t.gradient(out,xt).numpy().ravel())
    return np.mean(gs,0), np.std(gs,0)
res={}
for k in range(1,9):
    X,y=b.load_function(f"data/function_{k}")
    yt=np.log10(np.maximum(y,1e-30)) if k==1 else (np.log(y) if k==5 else y)
    mu_,sd_=yt.mean(),yt.std(); yz=(yt-mu_)/sd_
    # CV R2 NN vs GP (5-fold)
    cv=KFold(5,shuffle=True,random_state=0); pn=np.zeros(len(y)); pg=np.zeros(len(y))
    for tr,te in cv.split(X):
        ms=[train(X[tr],yz[tr],s,800) for s in range(3)]; pn[te]=ens_pred(ms,X[te])[0]
        pg[te]=(b.fit_gp(X[tr],yz[tr]).predict(X[te]))
    r2n,r2g=r2_score(yz,pn),r2_score(yz,pg)
    ms=ens_fit(X,yz); best=X[np.argmax(y)]
    g,gs=ens_grad(ms,best)
    # classification
    lab=(y>=np.quantile(y,0.7)).astype(int); base=max(lab.mean(),1-lab.mean())
    skf=StratifiedKFold(min(5,lab.sum()),shuffle=True,random_state=0)
    acc={}
    for nm,clf in [("logit",LogisticRegression(max_iter=2000)),("svm",SVC(kernel="rbf",C=10)),("nn",MLPClassifier((16,16),activation="tanh",alpha=1e-2,max_iter=3000,random_state=0))]:
        acc[nm]=cross_val_score(clf,X,lab,cv=skf).mean()
    sv=SVC(kernel="rbf",C=10).fit(X,lab); dec=sv.decision_function(X); near=np.argsort(np.abs(dec))[:3]
    res[k]=dict(r2n=r2n,r2g=r2g,g=g,gs=gs,acc=acc,base=base,nsv=sv.n_support_.sum(),n=len(y),near=[(np.round(X[i],3),round(float(y[i]),4),round(float(dec[i]),2)) for i in near],ms=ms,mu=mu_,sd=sd_)
    print(f"F{k} n={len(y)} R2 NN={r2n:.2f} GP={r2g:.2f} | acc base={base:.2f} logit={acc['logit']:.2f} svm={acc['svm']:.2f} nn={acc['nn']:.2f} nSV={sv.n_support_.sum()}")
    print("   grad@best:",np.round(g,2),"±",np.round(gs,2))
    print("   near-boundary:",res[k]["near"])
import pickle; pickle.dump({k:{kk:v for kk,v in r.items() if kk!="ms"} for k,r in res.items()},open("nn_week4.pkl","wb"))
# evaluate candidate queries with NN ensemble
Q={1:[0.616849,0.623151],2:[0.720000,0.750000],3:[0.626056,0.843138,0.415948],4:[0.391539,0.415197,0.408857,0.439226],
 5:[0,0.999999,0.999999,0.999999],6:[0.552485,0.280010,0.696918,0.902217,0.0],7:[0,0.211758,0.204118,0.139453,0.425050,0.746182],
 8:[0.164732,0.132984,0.096552,0.086671,0.999999,0.469628,0.132545,0.156272]}
for k,q in Q.items():
    X,y=b.load_function(f"data/function_{k}"); r=res[k]
    m,s=ens_pred(r["ms"],np.array([q])); mb,_=ens_pred(r["ms"],X[[np.argmax(y)]])
    print(f"F{k} NN pred query {m[0]*r['sd']+r['mu']:.4g}±{s[0]*r['sd']:.3g} vs NN at best {mb[0]*r['sd']+r['mu']:.4g}")
# F4: NN gradient-ascent step from best
X,y=b.load_function("data/function_4"); best=X[np.argmax(y)]; g,_=ens_grad(res[4]["ms"],best)
gp=b.fit_gp(X,y)
for st in [0.01,0.02,0.03]:
    c=np.clip(best+st*g/np.linalg.norm(g),0,b.UPPER); m,s=gp.predict(c[None],return_std=True); mn,_=ens_pred(res[4]["ms"],c[None])
    print("F4 grad step",st,b.fmt(c),f"GP {m[0]:.3f}±{s[0]:.3f} NN {mn[0]*res[4]['sd']+res[4]['mu']:.3f}")
X,y=b.load_function("data/function_6"); best=X[np.argmax(y)]; g,_=ens_grad(res[6]["ms"],best); gp=b.fit_gp(X,y)
for st in [0.02,0.04,0.06]:
    c=np.clip(best+st*g/np.linalg.norm(g),0,b.UPPER); m,s=gp.predict(c[None],return_std=True); mn,_=ens_pred(res[6]["ms"],c[None])
    print("F6 grad step",st,b.fmt(c),f"GP {m[0]:.3f}±{s[0]:.3f} NN {mn[0]*res[6]['sd']+res[6]['mu']:.3f}")
X,y=b.load_function("data/function_1"); gp=b.fit_gp(X,y)
for c in [[0.616849,0.623151],[0.620,0.612],[0.6100,0.6050]]:
    mn,s=ens_pred(res[1]["ms"],np.array([c])); print("F1",c,"NN log10",mn[0]*res[1]['sd']+res[1]['mu'])
