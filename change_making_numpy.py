# change_making_numpy.py
import argparse, numpy as np, time
from change_making_utils import make_dataset_6

def make_Xy(df, target='orderly'):
    feat_cols = [c for c in df.columns if c.endswith('_norm') or c.endswith('_ratio') or c in ['m_c6_over_c5','c5_le_2c4','c4_big_jump','c2_min','sum_last_two_norm','c3_over_c2']]
    X = df[feat_cols].to_numpy(dtype=np.float64)
    y = df[target].to_numpy(dtype=np.float64)
    return X, y, feat_cols

def split(X,y,seed=0):
    rng=np.random.default_rng(seed); idx=np.arange(len(y)); rng.shuffle(idx)
    X,y=X[idx],y[idx]; m=len(y); mtr=int(0.7*m); mv=int(0.15*m)
    return X[:mtr],y[:mtr],X[mtr:mtr+mv],y[mtr:mtr+mv],X[mtr+mv:],y[mtr+mv:]

def std_train(Xt, others):
    mu=Xt.mean(0,keepdims=True); sd=Xt.std(0,keepdims=True)+1e-8
    return (Xt-mu)/sd, [(X-mu)/sd for X in others], mu, sd

class MLP:
    def __init__(self, in_dim, h1=64, h2=32, seed=0, lr=2e-3, l2=1e-6, clip=1.0):
        self.rng=np.random.default_rng(seed)
        self.W1=self.rng.normal(0,1/np.sqrt(in_dim),(in_dim,h1)); self.b1=np.zeros((1,h1))
        self.W2=self.rng.normal(0,1/np.sqrt(h1),(h1,h2)); self.b2=np.zeros((1,h2))
        self.W3=self.rng.normal(0,1/np.sqrt(h2),(h2,1)); self.b3=np.zeros((1,1))
        self.lr, self.l2, self.clip = lr,l2,clip
    @staticmethod
    def relu(x): return np.maximum(0,x)
    @staticmethod
    def sigmoid(x): return 1/(1+np.exp(-x))
    def forward(self,X):
        z1=X@self.W1+self.b1; a1=self.relu(z1)
        z2=a1@self.W2+self.b2; a2=self.relu(z2)
        z3=a2@self.W3+self.b3
        return z3,(X,z1,a1,z2,a2,z3)
    def bce_with_logits(self,logits,ytrue):
        z=logits; y=ytrue
        loss = np.mean(np.log1p(np.exp(-np.abs(z))) + np.maximum(z,0) - y*z)
        loss += self.l2*(np.sum(self.W1**2)+np.sum(self.W2**2)+np.sum(self.W3**2))
        return loss
    def grads(self,cache,ytrue):
        X,z1,a1,z2,a2,z3=cache
        m=X.shape[0]
        p = 1/(1+np.exp(-z3))
        dZ3=(p - ytrue)/m
        dW3=a2.T@dZ3 + 2*self.l2*self.W3; db3=np.sum(dZ3,0,keepdims=True)
        da2=dZ3@self.W3.T; dz2=da2*(z2>0)
        dW2=a1.T@dz2 + 2*self.l2*self.W2; db2=np.sum(dz2,0,keepdims=True)
        da1=dz2@self.W2.T; dz1=da1*(z1>0)
        dW1=X.T@dz1 + 2*self.l2*self.W1; db1=np.sum(dz1,0,keepdims=True)
        # gradient clipping
        def clip(A):
            n=np.linalg.norm(A); 
            if n>self.clip and n>0: A*=self.clip/n
            return A
        return tuple(map(clip,(dW1,db1,dW2,db2,dW3,db3)))
    def step(self,grads):
        dW1,db1,dW2,db2,dW3,db3=grads
        self.W1-=self.lr*dW1; self.b1-=self.lr*db1
        self.W2-=self.lr*dW2; self.b2-=self.lr*db2
        self.W3-=self.lr*dW3; self.b3-=self.lr*db3
    def fit(self,X,y,epochs=100,batch=256,verbose_every=20,Xv=None,yv=None):
        m=len(y); rng=self.rng
        for ep in range(1,epochs+1):
            perm=rng.permutation(m); Xs=X[perm]; ys=y[perm].reshape(-1,1)
            for i in range(0,m,batch):
                Xb=Xs[i:i+batch]; yb=ys[i:i+batch]
                logits,cache=self.forward(Xb)
                _=self.bce_with_logits(logits,yb)
                self.step(self.grads(cache,yb))
            if verbose_every and ep%verbose_every==0 and Xv is not None:
                acc=self.score(Xv,yv)
                print(f"[NumPy] epoch {ep:4d}  val_acc={acc:.3f}")
    def predict(self,X): 
        z,_=self.forward(X); p=1/(1+np.exp(-z)); 
        return (p.reshape(-1)>=0.5).astype(np.int32)
    def score(self,X,y): 
        yhat=self.predict(X); 
        return float((yhat==y).mean())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--samples', type=int, default=3000)
    ap.add_argument('--epochs', type=int, default=120)
    args = ap.parse_args()

    df = make_dataset_6(seed=args.seed, n_samples=args.samples)
    X,y,_ = make_Xy(df)
    # split
    rng=np.random.default_rng(args.seed); idx=np.arange(len(y)); rng.shuffle(idx)
    X,y=X[idx],y[idx]; m=len(y); mtr=int(0.7*m); mv=int(0.15*m)
    Xtr,ytr,Xv,yv,Xte,yte = X[:mtr],y[:mtr],X[mtr:mtr+mv],y[mtr:mtr+mv],X[mtr+mv:],y[mtr+mv:]
    # standardize
    mu=Xtr.mean(0,keepdims=True); sd=Xtr.std(0,keepdims=True)+1e-8
    Xtrn=(Xtr-mu)/sd; Xvn=(Xv-mu)/sd; Xten=(Xte-mu)/sd

    model = MLP(in_dim=Xtrn.shape[1], seed=args.seed)
    t0=time.time()
    model.fit(Xtrn,ytr,epochs=args.epochs,verbose_every=20,Xv=Xvn,yv=yv)
    elapsed=time.time()-t0
    acc = model.score(Xten,yte)
    print(f"Test accuracy: {acc:.3f}  (train time {elapsed:.2f}s)")

if __name__=='__main__':
    main()
