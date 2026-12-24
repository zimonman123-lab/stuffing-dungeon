"""two simulations -> one grey picture: torch 8x8 frames on the left, puff glow (32) and puff smoke (32) on the right"""
import numpy as np, sys
from PIL import Image
from scipy.ndimage import gaussian_filter
T=sys.argv[1] if len(sys.argv)>1 else 'fire2/fire_torch22.npy'; F=np.load(T).astype(np.float32); G=np.load('fire/fire_puff10.npy').astype(np.float32); K=np.load('fire/smoke_puff10.npy').astype(np.float32)
W,H=128,256
def put(S,x,y,f,ex,ey,gam):
    h,w=f.shape; s=lambda t:t*t*(3-2*t); fx=s(np.clip(np.minimum(np.arange(w),w-1-np.arange(w))/ex,0,1)); fy=s(np.clip(np.minimum(np.arange(h),h-1-np.arange(h))/ey,0,1)); g=np.clip(f*fx[None]*fy[:,None],0,1)**gam
    S[y:y+H,x:x+W]=np.asarray(Image.fromarray((g*255).astype(np.uint8)).resize((W,H),Image.LANCZOS))
S=np.zeros((2048,2048),np.uint8)
for i in range(64):
    n=F.shape[2]/80; f=F[i][int(4*n):int(148*n)]; put(S,(i%8)*W,(i//8)*H,1-np.exp(-f*float(sys.argv[2] if len(sys.argv)>2 else .35)/n),6,8,1.)
idx=np.round(np.linspace(0,1,32)**1.25*52).astype(int); print(idx)
for i,k in enumerate(idx):
    f=G[k][4:148]; put(S,1024+(i%8)*W,(i//8)*H,1-np.exp(-f*.30),13,16,.8)
    f=K[k][4:148]; put(S,1024+(i%8)*W,1024+(i//8)*H,1-np.exp(-f*.16),13,16,.9)
im=Image.fromarray(S); im.save('fire/atlas.png'); import os; out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','assets','fx',''); os.makedirs(out,exist_ok=True)
im.convert('RGB').save(out+'fire.webp',quality=82,method=6); print(os.path.getsize(out+'fire.webp'))
im.resize((900,900)).save('fs.png')
