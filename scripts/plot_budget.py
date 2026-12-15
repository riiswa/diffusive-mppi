import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':7,'axes.linewidth':0.6,'font.family':'serif','pdf.fonttype':42})
Ks=[32,64,128,256,500,1024,2048,4096,8192]
M=[('vanilla','MPPI','#4C78A8','-','o'),('dni','Diffusive-MPPI (ours)','#F58518','-','s'),
   ('lf_mppi','LF-MPPI','#54A24B','--','^'),('lf_dni','Diffusive LF-MPPI (ours)','#7B2D8E','-','D')]
sr={m:[] for m,*_ in M}; cc={m:[] for m,*_ in M}; se={m:[] for m,*_ in M}
for K in Ks:
    for m,*_ in M:
        c=np.concatenate([np.load(f'results_budget/PointMass/K{K}{sf}/costs_{m}.npy') for sf in ('','_s1','_s2')])
        sr[m].append(100*(c.min(1)<=0).mean())
        per=100*c.sum(1)/c.shape[1]
        cc[m].append(per.mean()); se[m].append(per.std(ddof=1)/np.sqrt(len(per)))
fig,ax=plt.subplots(2,1,figsize=(3.3,1.85),sharex=True,gridspec_kw={'hspace':0.1})
for m,lab,col,ls,mk in M:
    ax[0].plot(Ks,sr[m],ls,color=col,marker=mk,ms=3.2,lw=1.2,label=lab)
    a=np.array(cc[m]); s=np.array(se[m])
    ax[1].plot(Ks,a,ls,color=col,marker=mk,ms=3.2,lw=1.2)
    ax[1].fill_between(Ks,a-s,a+s,color=col,alpha=0.15,lw=0)
ax[0].set_ylabel('success (%)'); ax[1].set_ylabel('cost (%)')
ax[0].set_ylim(-5,105); ax[1].set_ylim(0,100); ax[0].set_yticks([0,50,100]); ax[1].set_yticks([0,50,100])
ax[1].set_xscale('log',base=2); ax[1].set_xticks(Ks); ax[1].set_xticklabels([str(k) for k in Ks],fontsize=6)
ax[1].set_xlabel('rollouts per planning step $K$')
for a in ax:
    a.spines[['top','right']].set_visible(False); a.tick_params(width=0.6,length=2.5); a.grid(alpha=0.2,lw=0.4)
ax[0].legend(loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=2,frameon=False,fontsize=6,handlelength=1.8,columnspacing=1.0)
import os; os.makedirs('figures',exist_ok=True)
fig.savefig('figures/budget_sweep.pdf',bbox_inches='tight'); fig.savefig('figures/budget_sweep.png',dpi=160,bbox_inches='tight')

for m,*_ in M: print(m,[round(x,1) for x in sr[m]],[round(x,1) for x in cc[m]])
