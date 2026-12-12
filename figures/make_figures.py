import json, statistics as st, collections
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
B,O,A='#257de0','#f47230','#00b894'; T1,T2='#191919','#666666'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.edgecolor':'#cccccc','axes.labelcolor':T2,
 'xtick.color':T2,'ytick.color':T2,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#eeeeee','axes.axisbelow':True})
rows=json.load(open('results/tuned_runs.json'))
g=collections.defaultdict(list)
for r in rows: g[(r['model'].split('-')[0],r['dataset'],r['eval_set'],r['batch_size'])].append(r)
DS=['banking77','ag_news','imdb']; NAMES={'banking77':'Banking77','ag_news':'AG News','imdb':'IMDB'}
# Fig 2 final accuracy
fig,ax=plt.subplots(figsize=(7,3.4)); w=0.36
for i,(m,c,lab) in enumerate([('distilbert',B,'DistilBERT'),('roberta',O,'RoBERTa')]):
    mu=[st.mean([x['accuracy'] for x in g[(m,d,'full test',64)]])*100 for d in DS]
    sd=[st.stdev([x['accuracy'] for x in g[(m,d,'full test',64)]])*100 for d in DS]
    xs=[k+(i-0.5)*w for k in range(3)]
    ax.bar(xs,mu,w-0.03,yerr=sd,color=c,label=lab,capsize=3,error_kw={'ecolor':T1,'lw':1})
    for x,v in zip(xs,mu): ax.text(x,90.25,f'{v:.2f}',ha='center',fontsize=8.5,color='white',fontweight='bold')
ax.set_xticks(range(3)); ax.set_xticklabels([NAMES[d] for d in DS]); ax.set_ylim(90,97); ax.set_ylabel('Test accuracy (%)')
ax.legend(frameon=False,loc='upper left',ncol=2); fig.tight_layout(); fig.savefig('figures/fig2_final_acc.png',dpi=200)
# Fig 3 small data
sd_={'banking77':[(100,10.39),(500,59.84),(1000,79.06),(9002,92.41)],'ag_news':[(100,86.47),(500,88.87),(1000,89.13),(108000,94.70)],'imdb':[(100,79.33),(22500,93.04)]}
fig,ax=plt.subplots(figsize=(7,3.4))
for d,c in zip(DS,[B,O,A]):
    xs,ys=zip(*sd_[d]); ax.plot(xs,ys,'-o',color=c,lw=2,ms=6,label=NAMES[d])
    ax.annotate(f'{ys[-1]:.1f}',(xs[-1],ys[-1]),textcoords='offset points',xytext={'banking77':(-4,-15),'ag_news':(6,-3),'imdb':(4,-15)}[d],fontsize=8.5,color=T1)
ax.set_xscale('log'); ax.set_xlabel('Labelled training examples (log scale)'); ax.set_ylabel('Test accuracy (%)'); ax.set_ylim(0,100)
ax.legend(frameon=False,loc='lower right'); fig.tight_layout(); fig.savefig('figures/fig3_small_data.png',dpi=200)
# Fig 4 cost
fig,ax=plt.subplots(figsize=(7,3.4)); labs=[]; w=0.2
series=[('distilbert',64,B,'DistilBERT, batch 64',None),('distilbert',1,B,'DistilBERT, one at a time','//'),('roberta',64,O,'RoBERTa, batch 64',None),('roberta',1,O,'RoBERTa, one at a time','//')]
for i,(m,bs,c,lab,h) in enumerate(series):
    v=[st.mean([x['sec_per_1k_preds'] for x in g[(m,d,'llm subset',bs)]]) for d in DS]
    xs=[k+(i-1.5)*w for k in range(3)]
    ax.bar(xs,v,w-0.03,color=c if h is None else 'white',edgecolor=c,hatch=h,lw=1.2,label=lab)
    for x,y in zip(xs,v): ax.text(x,y*1.12,f'{y:.1f}' if y<10 else f'{y:.0f}',ha='center',fontsize=7.5,color=T1)
ax.set_yscale('log'); ax.set_ylim(0.1,60); ax.set_xticks(range(3)); ax.set_xticklabels([NAMES[d] for d in DS])
ax.set_ylabel('GPU-seconds per 1,000 predictions (log)'); ax.legend(frameon=False,ncol=2,fontsize=8,loc='upper left')
fig.tight_layout(); fig.savefig('figures/fig4_ft_cost.png',dpi=200)
# Fig 5 pilot accuracy vs cost
pilot={'banking77':{'Zero-shot':(32.5,463.9),'Few-shot':(92.5,823.8),'Chain-of-thought':(40.0,2206.8)},
 'ag_news':{'Zero-shot':(80.0,172.3),'Few-shot':(100.0,874.9),'Chain-of-thought':(92.5,1412.1)},
 'imdb':{'Zero-shot':(95.0,360.6),'Few-shot':(95.0,1147.4),'Chain-of-thought':(97.5,2881.6)}}
fig,axs=plt.subplots(1,3,figsize=(9,3.2),sharey=True)
for ax,d in zip(axs,DS):
    for m,c in [('distilbert',B),('roberta',O)]:
        acc=st.mean([x['accuracy'] for x in g[(m,d,'llm subset',64)]])*100; cost=st.mean([x['sec_per_1k_preds'] for x in g[(m,d,'llm subset',64)]])
        ax.scatter(cost,acc,s=60,color=c,marker='s',zorder=3,edgecolor='white',lw=1.5)
    for k,(a,cst) in pilot[d].items():
        ax.scatter(cst,a,s=60,color=A,marker='o',zorder=3,edgecolor='white',lw=1.5)
        ax.annotate({'Zero-shot':'ZS','Few-shot':'FS','Chain-of-thought':'CoT'}[k],(cst,a),textcoords='offset points',xytext=(0,7),ha='center',fontsize=8,color=T1)
    ax.set_xscale('log'); ax.set_xlim(0.1,10000); ax.set_title(NAMES[d],fontsize=10,color=T1); ax.set_ylim(0,105)
axs[0].set_ylabel('Accuracy (%)'); axs[1].set_xlabel('GPU-seconds per 1,000 predictions (log scale, batched)')
from matplotlib.lines import Line2D
h=[Line2D([],[],marker='s',ls='',color=B,ms=7,label='DistilBERT (fine-tuned)'),Line2D([],[],marker='s',ls='',color=O,ms=7,label='RoBERTa (fine-tuned)'),Line2D([],[],marker='o',ls='',color=A,ms=7,label='Llama 3.1 8B prompting (pilot)')]
fig.legend(handles=h,loc='upper center',ncol=3,frameon=False,fontsize=8.5,bbox_to_anchor=(0.5,1.02))
fig.tight_layout(rect=(0,0,1,0.92)); fig.savefig('figures/fig5_pilot.png',dpi=200)
# print subset means
for m in ['distilbert','roberta']:
  for d in DS: print(m,d,round(st.mean([x['accuracy'] for x in g[(m,d,'llm subset',64)]])*100,2),round(st.mean([x['macro_f1'] for x in g[(m,d,'full test',64)]])*100,2))
