# Minimal action-noise x state-noise grid, same style as the paper's Fig. 2 (serif, 'paper' colormap, log scale, lightest = below 1e-4).
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
plt.rcParams.update({'font.size':7,'font.family':'serif','pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':0.6})
cmap=LinearSegmentedColormap.from_list('paper',['#f6f1ea','#f9c98d','#F58518','#b0388c','#4a1a6b']).copy(); cmap.set_bad(cmap(0.0))
d=np.load('mc_grid_65536.npz'); sa,ss,p=d['sa'],d['ss'],d['p_white']; K=500
fig,ax=plt.subplots(figsize=(3.3,1.85))
im=ax.imshow(np.ma.masked_where(p<=0,p),origin='lower',aspect='auto',cmap=cmap,norm=LogNorm(1e-4,1),interpolation='nearest')
for i in range(len(sa)):                     # outline of the region p >= 1/K
    for j in range(len(ss)):
        if p[i,j]>=1/K:
            if j==0 or p[i,j-1]<1/K: ax.plot([j-.5,j-.5],[i-.5,i+.5],'k',lw=0.9)
            if i==0 or p[i-1,j]<1/K: ax.plot([j-.5,j+.5],[i-.5,i-.5],'k',lw=0.9)
            if i==len(sa)-1 or p[i+1,j]<1/K: ax.plot([j-.5,j+.5],[i+.5,i+.5],'k',lw=0.9)
ax.set_xticks(range(len(ss))); ax.set_xticklabels([f'{s:g}' for s in ss],fontsize=6.5)
ax.set_yticks(range(0,len(sa),2)); ax.set_yticklabels([f'{sa[i]:g}' for i in range(0,len(sa),2)],fontsize=6.5)
ax.tick_params(width=0.5,length=2); ax.set_xlabel('state noise $\\sigma$',fontsize=7.5); ax.set_ylabel('action noise $\\sigma_a$',fontsize=7.5)
ax.spines[['top','right']].set_visible(False)
cb=fig.colorbar(im,ax=ax,fraction=0.045,pad=0.02); cb.set_label('success probability',fontsize=7.5); cb.ax.tick_params(width=0.5,length=2,labelsize=6.5)
cb.set_ticks([1e-4,1e-3,1e-2,1e-1,1]); cb.set_ticklabels(['$10^{-4}$','$10^{-3}$','$10^{-2}$','$10^{-1}$','1'])
fig.savefig('mc_grid.pdf',bbox_inches='tight'); fig.savefig('mc_grid.png',bbox_inches='tight',dpi=220)
