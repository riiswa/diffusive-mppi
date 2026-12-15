# nu(t) = log(sigma/sigma_0) reconstructed from the logged concentration scores psi_t of the high-dimensional runs,
# with the update rule nu_{t+1} = clip(nu_t + eta (psi* - psi_t), -10, 5), nu_0 = 0 (eta = 0.1, psi* = 0.25).
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os; os.makedirs('figures',exist_ok=True)
R='results'   # results/<Task>/phi_<method>.npy written by mjp_mppi.py
plt.rcParams.update({'font.size':7,'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans'})
T=[('PointMass','point-mass'),('ReacherEasy','reacher-easy'),('ReacherHard','reacher-hard'),('BallInCup','ball-in-cup'),
   ('FingerSpin','finger-spin'),('CheetahRun','cheetah-run'),('SwimmerSwimmer6','swimmer-swimmer6'),('HopperStand','hopper-stand'),
   ('HopperHop','hopper-hop'),('WalkerStand','walker-stand'),('WalkerWalk','walker-walk'),('WalkerRun','walker-run'),
   ('FishSwim','fish-swim'),('HumanoidStand','humanoid-stand'),('HumanoidWalk','humanoid-walk'),('HumanoidRun','humanoid-run'),
   ('ant','ant'),('ant_ball','ant-ball'),('ant_u_maze','ant-u-maze'),('ant_big_maze','ant-big-maze')]
def nu_of(ph,eta=0.1,ps=0.25):
    nu=np.zeros(ph.shape[0]); out=[]
    for k in range(ph.shape[1]):
        out.append(nu.copy()); nu=np.clip(nu+eta*(ps-ph[:,k]),-10,5)
    return np.array(out).T
C={'dni':'#E08A2E','lf_dni':'#5E2A84'}; L={'dni':'Diffusive-MPPI','lf_dni':'Diffusive LF-MPPI'}
fig,axs=plt.subplots(4,5,figsize=(6.6,4.6),sharex=True,sharey=True)
for ax,(k,lab) in zip(axs.ravel(),T):
    for m in ('dni','lf_dni'):
        nu=nu_of(np.load(f'{R}/{k}/phi_{m}.npy').astype(float)); mu,sd=nu.mean(0),nu.std(0); t=np.arange(len(mu))
        ax.plot(t,mu,color=C[m],lw=1.0,label=L[m]); ax.fill_between(t,mu-sd,mu+sd,color=C[m],alpha=0.15,lw=0)
    ax.axhline(0,color='k',lw=0.4,alpha=0.5); ax.set_title(lab,fontsize=7.5)
    ax.spines[['top','right']].set_visible(False); ax.tick_params(length=2,width=0.5,labelsize=6.5)
for ax in axs[-1]: ax.set_xlabel('step')
for ax in axs[:,0]: ax.set_ylabel(r'$\nu(t)$')
h,l=axs[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=2,frameon=False,fontsize=7.5,bbox_to_anchor=(0.5,-0.01))
fig.tight_layout(rect=(0,0.04,1,1)); fig.savefig('figures/nu_highdim.pdf'); fig.savefig('figures/nu_highdim.png',dpi=130)
print('ok')
