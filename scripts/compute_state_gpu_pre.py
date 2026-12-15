# Pre-step-noise variant (Eq. 3) of compute_state_gpu.py: p_sigma(s) for random-action rollouts, NMC rollouts per state-cell.
import os, sys, time, numpy as np
import jax, jax.numpy as jnp
from jax import random
H=200; SIGMA_U=0.5; VR=0.14
NX, NV = 90, 90
NMC = int(sys.argv[1]) if len(sys.argv)>1 else 32768
CHUNK = 900            # cells per chunk
xs=np.linspace(-1.2,0.44,NX); vs=np.linspace(-0.07,0.07,NV)
SIGMAS=[0.0,0.01,0.025,0.05]
X,V=np.meshgrid(xs,vs,indexing='ij'); X=X.reshape(-1).astype(np.float32); V=V.reshape(-1).astype(np.float32)

@jax.jit
def run_chunk(key, x0, v0, sigma):
    n=x0.shape[0]
    x=jnp.repeat(x0[:,None],NMC,1); v=jnp.repeat(v0[:,None],NMC,1)
    def body(c,k):
        x,v,hit=c
        ka,kn=random.split(k)
        a=jnp.clip(SIGMA_U*random.normal(ka,(n,NMC)),-1.,1.)
        v=v+sigma*VR*random.normal(kn,(n,NMC))   # Eq. (3): noise enters the state passed to the dynamics
        v=jnp.clip(v+0.0015*a-0.0025*jnp.cos(3*x),-0.07,0.07)
        x=jnp.clip(x+v,-1.2,0.6); v=jnp.where(x<=-1.2,0.,v)
        hit=hit|(x>=0.45)
        return (x,v,hit),None
    (x,v,hit),_=jax.lax.scan(body,(x,v,jnp.zeros((n,NMC),bool)),random.split(key,H))
    return hit.mean(1)

out={}
for si,s in enumerate(SIGMAS):
    t0=time.time(); ps=[]
    for ci,i in enumerate(range(0,NX*NV,CHUNK)):
        key=random.PRNGKey(1000*si+ci)
        ps.append(np.array(run_chunk(key,jnp.array(X[i:i+CHUNK]),jnp.array(V[i:i+CHUNK]),jnp.float32(s))))
    p=np.concatenate(ps).reshape(NX,NV); out['p_'+str(s)]=p
    print(s,'mean=%.3f frac(p>0.002)=%.3f p(-0.5,0)=%.4f'%(p.mean(),(p>0.002).mean(),p[np.abs(xs+0.5).argmin(),np.abs(vs).argmin()]),'%.0fs'%(time.time()-t0),flush=True)
import os; os.makedirs('heatmap',exist_ok=True)
np.savez(f'heatmap/p_state_pre_gpu{NMC}.npz',xs=xs,vs=vs,sigmas=np.array(SIGMAS),**out)
