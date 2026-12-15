# Mountain Car, fixed start (-0.5, 0), random-action rollouts of H=200 steps (nominal plan mu=0).
# p(sigma_a, sigma): probability that ONE rollout reaches the goal, for white and low-frequency (beta=2) action noise of scale sigma_a,
# with state noise of scale sigma (fraction of the velocity range, velocity only, before the dynamics, as in Eq. (3)).
import sys, time, numpy as np, jax, jax.numpy as jnp
from jax import random
sys.path.insert(0, '.')
from planning import colored_noise_batch
H=200; VR=0.14; NMC=int(sys.argv[1]) if len(sys.argv)>1 else 65536; K=500; BETA=2.0
SA=np.array([0.05,0.1,0.2,0.35,0.5,0.75,1.0,1.5,2.0]); SS=np.array([0.0,0.005,0.01,0.02,0.03,0.05,0.075,0.1])
@jax.jit
def run(key, sa, ss, colored):
    ka,kn=random.split(key)
    base=jax.lax.cond(colored, lambda: colored_noise_batch(ka,NMC,H,BETA), lambda: random.normal(ka,(NMC,H)))
    a=jnp.clip(sa*base,-1.,1.).T                       # (H, NMC)
    dn=(ss*VR*random.normal(kn,(H,NMC)))
    def body(c,inp):
        x,v,hit=c; ak,dk=inp
        v=v+dk
        v=jnp.clip(v+0.0015*ak-0.0025*jnp.cos(3*x),-0.07,0.07)
        x=jnp.clip(x+v,-1.2,0.6); v=jnp.where(x<=-1.2,0.,v)
        return (x,v,hit|(x>=0.45)),None
    (x,v,hit),_=jax.lax.scan(body,(jnp.full((NMC,),-0.5),jnp.zeros(NMC),jnp.zeros(NMC,bool)),(a,dn))
    return hit.mean()
out={}
for ci,colored in enumerate([False,True]):
    P=np.zeros((len(SA),len(SS)))
    for i,sa in enumerate(SA):
        for j,ss in enumerate(SS):
            P[i,j]=float(run(random.PRNGKey(7919*ci+101*i+j),jnp.float32(sa),jnp.float32(ss),colored))
    out['p_lf' if colored else 'p_white']=P
    print('LF' if colored else 'white'); print(np.array2string(P,precision=5,suppress_small=False),flush=True)
np.savez(f'mc_grid_{NMC}.npz',sa=SA,ss=SS,K=K,**out)
