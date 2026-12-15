import sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
plt.rcParams.update({'hatch.color':'white','hatch.linewidth':0.7,'font.size':7,'font.family':'serif','pdf.fonttype':42,'axes.linewidth':0.6})
src=sys.argv[1]; tag=sys.argv[2]; cmname=sys.argv[3] if len(sys.argv)>3 else 'viridis'
from matplotlib.colors import LinearSegmentedColormap
if cmname=='paper':
    cmap=LinearSegmentedColormap.from_list('paper',['#f6f1ea','#f9c98d','#F58518','#b0388c','#4a1a6b'])
    HC='#222222'; LC='#222222'
elif cmname=='magma_r':
    cmap=plt.get_cmap('magma_r'); HC='#222222'; LC='#222222'
else:
    cmap=plt.get_cmap(cmname); HC='white'; LC='w'
plt.rcParams['hatch.color']=HC
cmap=cmap.copy(); cmap.set_bad(cmap(0.0))
d=np.load(src); xs=d['xs']; vs=d['vs']; S=d['sigmas']
fig,ax=plt.subplots(2,2,figsize=(3.3,3.0),sharex=True,sharey=True,gridspec_kw={'hspace':0.08,'wspace':0.06})
for s,x in zip(S,ax.ravel()):
    p=d['p_'+str(s)].T
    p=np.ma.masked_where(p<=0,p)
    im=x.imshow(p,origin='lower',extent=[xs[0],xs[-1],vs[0],vs[-1]],aspect='auto',cmap=cmap,norm=LogNorm(1e-4,1),interpolation='nearest')
    x.set_xlim(xs[0],xs[-1])
    dark = s<0.02
    x.text(0.04,0.94,r'$\sigma=%g$'%s,transform=x.transAxes,fontsize=9,va='top',ha='left',color='k',
           bbox=dict(boxstyle='round,pad=0.15',fc='w',ec='none',alpha=0.7))
    x.tick_params(width=0.5,length=2,labelsize=8.5); x.set_xticks([-1,-0.5,0]); x.set_yticks([-0.05,0,0.05])
for x in ax[1]: x.set_xlabel('position',fontsize=10)
for x in ax[:,0]: x.set_ylabel('velocity',fontsize=10)
cb=fig.colorbar(im,ax=ax,fraction=0.045,pad=0.02); cb.set_label('success probability',fontsize=10); cb.ax.tick_params(width=0.5,length=2,labelsize=8.5)
cb.set_ticks([1e-4,1e-3,1e-2,1e-1,1]); cb.set_ticklabels(['$10^{-4}$','$10^{-3}$','$10^{-2}$','$10^{-1}$','1'])
import os; os.makedirs('figures',exist_ok=True)
fig.savefig(f'figures/heatmap_state_{tag}.png',dpi=220,bbox_inches='tight'); fig.savefig(f'figures/heatmap_state_{tag}.pdf',bbox_inches='tight')
