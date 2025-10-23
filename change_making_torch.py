# change_making_torch.py
import argparse, numpy as np, time, torch, torch.nn as nn, torch.optim as optim
from change_making_utils import make_dataset_6

def make_Xy(df, target='orderly'):
    feat_cols = [c for c in df.columns if c.endswith('_norm') or c.endswith('_ratio') or c in ['m_c6_over_c5','c5_le_2c4','c4_big_jump','c2_min','sum_last_two_norm','c3_over_c2']]
    X = df[feat_cols].to_numpy(dtype=np.float32)
    y = df[target].to_numpy(dtype=np.float32)
    return X, y, feat_cols

def split(X,y,seed=0):
    rng=np.random.default_rng(seed); idx=np.arange(len(y)); rng.shuffle(idx)
    X,y=X[idx],y[idx]; m=len(y); mtr=int(0.7*m); mv=int(0.15*m)
    return X[:mtr],y[:mtr],X[mtr:mtr+mv],y[mtr:mtr+mv],X[mtr+mv:],y[mtr+mv:]

def std_train(Xt, others):
    mu=Xt.mean(0,keepdims=True); sd=Xt.std(0,keepdims=True)+1e-8
    return (Xt-mu)/sd, [(X-mu)/sd for X in others], mu, sd

class MLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net=nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )
    def forward(self,x): return self.net(x)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--samples', type=int, default=3000)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--lr', type=float, default=1e-3)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    df = make_dataset_6(seed=args.seed, n_samples=args.samples)
    X,y,_ = make_Xy(df)
    Xtr,ytr,Xv,yv,Xte,yte = split(X,y,seed=args.seed)
    Xtrn,[Xvn,Xten],mu,sd = std_train(Xtr,[Xv,Xte])

    device=torch.device('cpu')
    Xtr_t=torch.tensor(Xtrn, dtype=torch.float32).to(device)
    ytr_t=torch.tensor(ytr.reshape(-1,1), dtype=torch.float32).to(device)
    Xte_t=torch.tensor(Xten, dtype=torch.float32).to(device)
    Xv_t=torch.tensor(Xvn, dtype=torch.float32).to(device); yv_t=torch.tensor(yv.reshape(-1,1), dtype=torch.float32).to(device)

    model=MLP(in_dim=Xtrn.shape[1]).to(device)
    opt=optim.Adam(model.parameters(), lr=args.lr)
    lossf=nn.BCEWithLogitsLoss()

    t0=time.time()
    for ep in range(1, args.epochs+1):
        model.train(); opt.zero_grad()
        logits=model(Xtr_t); loss=lossf(logits, ytr_t)
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if ep%20==0:
            with torch.no_grad():
                model.eval(); val = torch.sigmoid(model(Xv_t)).cpu().numpy().reshape(-1)
                vacc = ((val>=0.5)==yv).mean()
                print(f"[Torch] epoch {ep:4d}  val_acc={vacc:.3f}")
    elapsed=time.time()-t0
    with torch.no_grad():
        p = torch.sigmoid(model(Xte_t)).cpu().numpy().reshape(-1)
    acc = float(((p>=0.5)==yte).mean())
    print(f"Test accuracy: {acc:.3f}  (train time {elapsed:.2f}s)")

if __name__=='__main__':
    main()
