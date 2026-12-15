# usage: evalnet.py NET_PT H LABELS_TARGET_FILE  FILES...   (held split as train_nnue.py, MAE vs target labels)
import sys, numpy as np, torch, torch.nn as nn
NET, H, TGT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
files = sys.argv[4:]
B=[];ST=[];Y=[];GI=[];gid={}
for fn in files:
    for line in open(fn):
        f=line.split(None,5)
        if len(f)<4 or len(f[0])!=64: continue
        s=int(f[2])
        if abs(s)>=30000: continue
        B.append(f[0]); ST.append(1 if f[1]=='w' else 0); Y.append(max(-1000,min(1000,s))/100.0); GI.append(gid.setdefault(f[3],len(gid)))
N=len(B)
Bn=np.frombuffer(''.join(B).encode(),dtype=np.uint8).reshape(N,64)
GI=np.array(GI); Y=np.array(Y,dtype=np.float32); ST=np.array(ST)
IW=np.empty((N,64),dtype=np.int64); IB=np.empty((N,64),dtype=np.int64)
sq=np.arange(64,dtype=np.int64)[None,:]
v=Bn.astype(np.int64)-103; kind=np.abs(v)-1; wp=v>0
iw=np.where(wp,0,384)+kind*64+sq; ib=np.where(wp,384,0)+kind*64+(sq^56)
IW=np.where(v==0,768,iw); IB=np.where(v==0,768,ib)
ng=len(gid); rng=np.random.default_rng(0)
held_g=rng.permutation(ng)<max(1,ng//10); held=np.where(held_g[GI])[0]
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb_w=nn.Embedding(769,H,padding_idx=768); self.emb_b=nn.Embedding(769,H,padding_idx=768)
        self.bias=nn.Parameter(torch.zeros(H)); self.out=nn.Linear(2*H,1)
    def forward(self,iw,ib,stm):
        aw=(self.emb_w(iw).sum(1)+self.bias).clamp(0,1); ab=(self.emb_b(ib).sum(1)+self.bias).clamp(0,1)
        wf=torch.cat([aw,ab],1); bf=torch.cat([ab,aw],1)
        x=torch.where(stm.unsqueeze(1)>0,wf,bf); return self.out(x).squeeze(1)
net=Net(); net.load_state_dict(torch.load(NET,map_location='cpu')); net.eval()
# target labels
T=[]
for line in open(TGT):
    f=line.split(None,5)
    if len(f)<4 or len(f[0])!=64: continue
    s=int(f[2])
    if abs(s)>=30000: continue
    T.append(max(-1000,min(1000,s))/100.0)
T=np.array(T,dtype=np.float32)
assert len(T)==N, (len(T),N)
ps=[]
with torch.no_grad():
    for i in range(0,len(held),8192):
        idx=held[i:i+8192]
        ps.append(net(torch.from_numpy(IW[idx]),torch.from_numpy(IB[idx]),torch.from_numpy(ST[idx].astype(np.int64))).numpy())
p=np.concatenate(ps)
print("held rows",len(held),"MAE vs target",round(float(np.abs(p-T[held]).mean()),4),"MAE vs own",round(float(np.abs(p-Y[held]).mean()),4))
