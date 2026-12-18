"""Regenerate both plots from the action records in the two code archives."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import json,sys
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Serif','font.size':11,'axes.titlesize':12,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'legend.fontsize':10,'legend.frameon':False,'xtick.labelsize':10.5,'ytick.labelsize':10.5})
base=Path(sys.argv[1] if len(sys.argv)>1 else '/runs')
out=Path(sys.argv[2] if len(sys.argv)>2 else '/work')
def save(k):
 for ext in ['-evidence.pdf','-llm.png']:
  plt.savefig(out/(k+ext),bbox_inches='tight',pad_inches=.035,dpi=180)
 plt.close()
if (base/'afm-test').exists():
 data=json.loads((base/'afm-test/results.json').read_bytes())
 fig,axes=plt.subplots(1,2,figsize=(8.5,2.58),layout='constrained')
 for ax,key,title in zip(axes,['2','4'],['Wire, negative offset','Fine polymer, positive offset']):
  ax.axhline(3,color='.62',linestyle=':',zorder=-1)
  for arm,name,c,style in [('matrixGP','GP','#1e5372','-'),('joint','LLM','#a34513','--')]:
   r=next(x for x in data if x['id']==key and x['arm']==arm)
   ax.step(range(21),[0]+r['hits'],where='post',c=c,ls=style,lw=2.3,label=name)
   if r['b3']:ax.scatter([r['b3']],[3],s=36,c=c,zorder=5)
  ax.set(xlim=(0,20.4),ylim=(-.12,5.25),yticks=range(6),xticks=range(0,21,5),title=title,xlabel='Query number')
  ax.legend(loc='upper left',ncol=2)
 axes[0].set_ylabel('Targets found')
 save('1.22')
if (base/'tem-test').exists():
 data=json.loads((base/'tem-test/results.json').read_bytes())
 fig,ax=plt.subplots(figsize=(8.5,2.58),layout='constrained')
 s=['nominal','slower','reverse','rotate','memory','mixed']
 for j,(arm,name,c) in enumerate([('matrix','Matrix','#1e5372'),('joint','LLM','#b4561e'),('minrisk','Minimum risk','#498475')]):
  y=[sum(x['images'] for x in data if x['scenario']==i and x['arm']==arm) for i in s]
  print(arm,y,sum(y))
  bars=ax.bar(np.arange(6)+(j-1)*.26,y,.246,label=name,color=c)
  ax.bar_label(bars,fontsize=9,padding=1)
 ax.set_xticks(range(6),['Nominal','Slow','Reversal','Rotation','Lag','Mixed'])
 ax.set(ylabel='Frames per 12 runs',ylim=(0,85),yticks=[0,20,40,60])
 ax.legend(loc='upper center',ncol=3,bbox_to_anchor=(.5,1.08))
 save('1.28')
