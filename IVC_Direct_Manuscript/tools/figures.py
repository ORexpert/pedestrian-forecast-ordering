"""Vector plots for IVC from the locked arrays and a disclosed illustrative example."""
from pathlib import Path
import matplotlib as mpl,numpy as np, pandas as pd
mpl.use('Agg')
from matplotlib import pyplot as p
from matplotlib.patches import FancyArrowPatch,Rectangle
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
R=Path(__file__).resolve().parents[1];D=R.parent/'Direct_Ordering/analysis'
P=R/'paper/Main'
(R/'rendering').mkdir(exist_ok=True)
(R/'paper/Editorial').mkdir(exist_ok=True)
sample=R/'rendering/case195.npz'
ink='#152e44';gray='#506579';faint='#d8e2e8';muted='#91a9ba';teal='#006f68';orange='#be5118';blue='#385d9e';purple='#785197';pal='#e3f2ef'
mpl.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':muted,'xtick.color':gray,'ytick.color':gray,'font.size':9.6,'axes.labelsize':9.3,'xtick.labelsize':8.6,'ytick.labelsize':8.6,'pdf.fonttype':42,'pdf.compression':9,'axes.linewidth':.75,'lines.solid_capstyle':'round','mathtext.fontset':'dejavusans','axes.spines.top':False,'axes.spines.right':False,'xtick.major.size':3,'ytick.major.size':3})
def save(fig,name):
    path=P/(name+'.pdf') if name.startswith('Fig') else R/'paper/Editorial'/f'{name}.pdf'
    fig.savefig(path,metadata={'Creator':'Matplotlib 3.11.2','CreationDate':None})
    fig.savefig(R/'rendering'/f'{name}.png',dpi=133)
    p.close(fig)
def text(f,x,y,s,c=ink,sz=10,w='normal',ha='left'):
    f.text(x,y,s,color=c,fontsize=sz,fontweight=w,ha=ha,va='center')
def arrow(f,a,b):
    f.add_artist(FancyArrowPatch(a,b,arrowstyle='-|>',color=gray,lw=1.2,mutation_scale=11,shrinkA=0,shrinkB=0,transform=f.transFigure))
def line(f,a,b):
    f.add_artist(Line2D(*zip(a,b),lw=.8,color=faint,transform=f.transFigure))
def paths(ax,sim=False):
    ax.axis('off')
    v=s['sim'][::8] if sim else s['x']
    v=np.concatenate([np.zeros((len(v),1,2)),v],axis=1)
    lc=LineCollection(v,colors=teal if sim else blue,alpha=.18 if sim else .58,linewidths=.66 if sim else 1.04)
    ax.add_collection(lc)
    ax.scatter(*v[:,-1].T,s=4 if sim else 10,edgecolors='none',c=teal if sim else blue,alpha=.47 if sim else 1)
    ax.plot(*s['h'].T,'o-',ms=2.8,lw=1.9,c=ink)
    ax.scatter(0,0,s=25,c=ink,zorder=8)
    if sim:ax.set(xlim=(-5,16.5),ylim=(-8.5,8.5))
    else: ax.set(xlim=(-4.8,8.4),ylim=(-3.6,3.94))
    ax.set_aspect('equal',adjustable='box')
def cloud(ax,guide=True):
    v=s['v'];q=s['q'];f=v[0,0];y=v[:,1]*100
    ax.axvspan(.725,f,color=pal,zorder=-3)
    ax.axvline(f,color=orange,lw=.9,ls=(0,(3,2)))
    ax.scatter(v[:,0],y,c=np.where(v[:,0]<=f,'#4a998e','#a5b7c5'),s=4,alpha=.53,linewidths=0)
    for j,marker,c in zip(q,['s','o','D'],[orange,blue,teal]):
        ax.scatter(v[j,0],y[j],s=35,marker=marker,color=c,edgecolors='white',linewidths=.65,zorder=5)
    ax.set(xlim=(.725,.894),ylim=(3.25,13.2),xticks=[.74,.80,.86],yticks=[4,8,12])
    ax.set_xlabel('Mean error (m)',labelpad=2)
    ax.set_ylabel('Simulated jumps (%)',labelpad=2)
    if guide:
        ax.text(f-.002,12.3,'Kept',ha='right',color=teal,fontsize=8.2,fontweight='bold')
        for j,l,c,end in zip(q,['FPS','Error only','Selected'],[orange,blue,teal],[(.783,11.75),(.794,6.5),(.794,4.1)]):
            ax.annotate(l,(v[j,0],y[j]),xytext=end,ha='left',va='center',color=c,fontsize=8.8,fontweight='bold',arrowprops=dict(arrowstyle='-',color=c,lw=.8,shrinkB=4,shrinkA=1))
def trace(ax,labels=True):
    k=np.arange(5,21)
    for key,c,shape in [('c1',orange,'s'),('c2',teal,'o')]:
        ax.step(k,s[key],where='post',color=c,lw=1.9)
        ax.scatter(k,s[key],marker=shape,color=c,s=13 if key=='c1'else 9,zorder=4)
    ax.set(xlim=(4.5,20.5),ylim=(.21,.90),xticks=[5,10,15,20],yticks=[.3,.5,.7,.9])
    ax.set_xlabel('Candidates revealed',labelpad=3);ax.set_ylabel('Path error (m)',labelpad=3)
    ax.grid(axis='y',color=faint,linewidth=.7);ax.set_axisbelow(True)
    if labels:
        ax.annotate('',xy=(12.8,.519),xytext=(12.8,.330),arrowprops=dict(arrowstyle='<->',shrinkA=0,shrinkB=0,color=ink,lw=1))
        ax.annotate('Rise of 19 cm',xy=(11,.53),xytext=(11,.70),color=orange,ha='left',va='bottom',fontsize=9.2,fontweight='bold',arrowprops=dict(arrowstyle='-',lw=.8,color=orange))
        ax.text(16.1,.232,'Ours',color=teal,fontweight='bold',fontsize=8.9)
        ax.text(16.35,.553,'FPS',color=orange,fontweight='bold',fontsize=8.9)
        ax.hlines(.330,9,12.8,color=gray,lw=.8,ls=':')
def framework():
    f=p.figure(figsize=(7.45,3.90))
    for x,k,z in [(.014,'1','Forecasts and futures'),(.365,'2','Search over orders'),(.705,'3','One list, 16 budgets')]:
        text(f,x,.946,k,teal,10.8,'bold');text(f,x+.025,.946,z,ink,10.1,'bold')
    line(f,(.012,.9),(.987,.9))
    paths(f.add_axes([.005,.506,.274,.313]));paths(f.add_axes([.005,.123,.274,.286]),True)
    text(f,.141,.841,'20 fixed candidates',blue,9.2,'bold','center')
    text(f,.141,.449,'1,024 possible futures',teal,9.2,'bold','center')
    arrow(f,(.265,.65),(.304,.55));arrow(f,(.265,.31),(.304,.45))
    cloud(f.add_axes([.368,.281,.230,.516]))
    arrow(f,(.611,.553),(.646,.553))
    trace(f.add_axes([.730,.281,.252,.516]))
    for x,s0,s1 in [(.142,'8 observed positions','Motion model + kinematics'),(.478,'Two swap searches','2,899 entries with repeats'),(.857,'First six candidate IDs','')]:
        text(f,x,.091,s0,ink,8.9,'bold','center');text(f,x,.038,s1,gray,8.15,'normal','center')
    for ii,n in enumerate(s['order'][:6]):
        x0=.726+ii*.044
        f.add_artist(Rectangle((x0,.012),.041,.050,fc=teal,ec='none',transform=f.transFigure))
        text(f,x0+.0205,.037,str(n+1),'white',8.6,'bold','center')
    save(f,'Fig1')
def example():
    f=p.figure(figsize=(7.45,2.87))
    for x,k,l in [(.014,'A','Two paths, one destination'),(.534,'B','A change of winner at ten candidates')]:
        text(f,x,.942,k,teal,10.7,'bold');text(f,x+.028,.942,l,ink,10.1,'bold')
    ax=f.add_axes([.074,.266,.396,.54])
    for ar,c,m,ls in [(s['x'][8],blue,'o','-'),(s['x'][7],orange,'s','-'),(s['y'],ink,'','--')]:
        t=np.vstack([[0,0],ar]);ax.plot(*t.T,color=c,marker=m,lw=1.6,ms=2.8,ls=ls);ax.scatter(*t[-1],s=19,c=c,zorder=6)
    ax.scatter(*s['y'][-1],s=42,c=ink,marker='*',zorder=6)
    for j,c in [(7,orange),(8,blue)]:ax.plot(*np.stack([s['x'][j,-1],s['y'][-1]]).T,lw=1.25,ls=':',c=c)
    ax.set(xlim=(-.2,7.9),ylim=(-.69,1.73),yticks=[-.5,0,.5,1,1.5],xticks=[0,2,4,6]);ax.grid(color=faint,lw=.6);ax.set_axisbelow(True)
    ax.set_ylabel('Lateral (m)',labelpad=1);ax.set_xlabel('Forward (m)',labelpad=1)
    ax=f.add_axes([.58,.25,.392,.548])
    for xx,i in enumerate([8,7]):
        ax.bar(np.array([0,1])+.33*(xx-.5),[s['f'][i],s['a'][i]],width=.29,color=[blue,orange][xx])
        for m,dy in enumerate([s['f'][i],s['a'][i]]):ax.text(m+.33*(xx-.5),dy+.033,f'{dy:.2f}',ha='center',fontsize=9.1)
    ax.set(xticks=[0,1],xticklabels=['Endpoint error','Path error'],yticks=[0,.5,1],ylim=(0,1.26));ax.set_ylabel('Error (m)',labelpad=2);ax.grid(axis='y',color=faint,lw=.7);ax.set_axisbelow(True)
    f.legend(handles=[Line2D([],[],label='Observed future',color=ink,ls='--'),Line2D([],[],label='Winner at 9',color=blue,marker='o',markersize=4),Line2D([],[],label='Winner at 10',color=orange,marker='s',markersize=4)],loc='center',bbox_to_anchor=(.5,.066),ncol=3,frameon=False,fontsize=9.2)
    save(f,'Fig2')
def effects():
    f=p.figure(figsize=(7.45,4.37))
    raw=pd.concat([pd.read_csv(D/(a+'_primary.csv'))for a in ['dev','previous']])
    order=[(d,m)for d in ['ETH_UCY','SDD']for m in ['PCCSNet','DD-MDN','MoFlow']]+[(k,'PCCSNet')for k in ['JRDB','DUT','Temporal','Site']]
    yy=[10,9,8,6.8,5.8,4.8,3.6,2.4,1.2,0]
    for x,ref,title,color,xt,xlim in [(.365,'HYPER_FPS','vs. endpoint FPS',teal,[0,2,4,6],(-1,6.5)),(.708,'sharedOff','vs. error only',blue,[-1,0,1,2,3],(-1.6,3.55))]:
        ax=f.add_axes([x,.156,.268,.758]);ax.set(ylim=(-.65,10.65),xlim=xlim,yticks=[],xticks=xt)
        ax.spines['left'].set_visible(False)
        ax.axvline(0,c=ink,lw=1,ls=(0,(3,2)));ax.grid(axis='x',color=faint,lw=.6);ax.set_axisbelow(True)
        text(f,x+.134,.955,title,ink,10,'bold','center')
        for j,((d,pred),y)in enumerate(zip(order,yy)):
            z=raw.query('dataset==@d and predictor==@pred and reference==@ref').iloc[0]
            ax.plot([z.lo,z.hi],[y,y],lw=1.65,c=color)
            ax.scatter(z.gain,y,color=color,edgecolor='white',lw=.7,s=33,zorder=9)
            if x<.5:
                name=['ETH/UCY','','','SDD','','','JRDB','VCI-DUT','Edinburgh','THÖR'][j]
                text(f,.011,.156+.758*(y+.65)/11.3,name,ink,9.2,'bold')
                text(f,.169,.156+.758*(y+.65)/11.3,pred,gray,9.2)
    for x,t in [(.011,'Collection'),(.169,'Forecaster')]:text(f,x,.955,t,ink,9.8,'bold')
    for y in [7.4,4.2,3,1.8,.6]:
        l=.156+.758*(y+.65)/11.3
        line(f,(.01,l),(.982,l))
    text(f,.663,.036,'Reduction in jump rate (percentage points)',ink,9.5,'normal','center')
    save(f,'Fig3')
def graphical():
    f=p.figure(figsize=(7.5,3))
    paths(f.add_axes([.01,.281,.274,.514]))
    text(f,.139,.89,'20 forecasts',blue,12,'bold','center')
    text(f,.139,.148,'Same coordinates',gray,10,'normal','center')
    arrow(f,(.263,.53),(.303,.53))
    text(f,.457,.89,'Reordering',teal,12,'bold','center')
    ax=f.add_axes([.315,.295,.278,.445]);ax.axis('off')
    for j,k in enumerate(['ref','order']):
        col=[orange,teal][j]
        for i,v in enumerate(s[k][:6]):
            ax.add_patch(Rectangle((i+.04,1.3-j*1.2),.91,.91,fc=col,edgecolor='none'))
            ax.text(i+.495,1.76-j*1.2,str(v+1),ha='center',va='center',fontsize=9.8,color='white',weight='bold')
    ax.set(xlim=(0,6),ylim=(-.3,2.6));text(f,.455,.148,'First six candidate IDs',gray,10,'normal','center')
    arrow(f,(.604,.53),(.642,.53))
    text(f,.824,.89,'Path error (m)',ink,12,'bold','center')
    ax=f.add_axes([.713,.278,.267,.465]);trace(ax,False)
    ax.set_xlabel('');ax.set_ylabel('');ax.tick_params(labelsize=10)
    text(f,.85,.145,'Candidate budget',gray,10,'normal','center')
    text(f,.39,.045,'Endpoint FPS',orange,10.1,'bold','right')
    text(f,.432,.045,'Ordering with jump risk',teal,10.1,'bold')
    save(f,'Graphical_abstract')
if __name__ == '__main__':
    effects()
    print('Figure 3 written from the public development estimates.')
    if sample.exists():
        with np.load(sample, allow_pickle=False) as s:
            framework()
            example()
            graphical()
        print('Figures 1 and 2 and the graphical abstract written from the local example.')
    else:
        print('Other plots require the local Edinburgh example. See DATA_SOURCES.md.')
