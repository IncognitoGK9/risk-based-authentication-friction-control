"""Figures 1-4 of the paper. Run from the work directory: python ../src/make_figures.py ../figures
Figures 1-2: monthly legitimate step-up rate for two scorers. Figure 3: detection against the number of poisoned events; Figure 4: sustained attack (poison.json)."""
import numpy as np, json, sys, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'experiments.py')).read().split("NAMES=['freeman'")[0])
fd=sys.argv[1]; os.makedirs(fd,exist_ok=True); V=json.load(open('experiments.json'))
plt.rcParams.update({'font.size':11,'font.family':'serif','axes.spines.top':False,'axes.spines.right':False})
mons=['Sep 2020','Oct','Nov','Dec','Jan 2021','Feb']
RULES=(('Split conformal',dict(method='split',strat=False),':','C1'),('Monthly recalibration',dict(method='monthly'),'-.','C2'),('Rolling window',dict(method='roll'),'--','C4'),('Mondrian+ACI',dict(method='aci'),'-','C3'),('BAS (proposed)',bas(0.05),'-','C0'))
for num,(name,ttl) in enumerate((('hf_0','HistoryFormer'),('lgbm_0','LightGBM')),1):
    s=sc[name].astype(np.float64); fig,ax=plt.subplots(figsize=(7.0,4.0))
    for lab,kw,ls,c in RULES:
        fl,_=control(s,0.05,**kw); ax.plot(mons,[100*fl[leg&(month==m)].mean() for m in range(6)],ls,color=c,marker='o',ms=4,lw=1.8,label=lab)
    ax.axhline(5,color='k',lw=0.9); ax.text(5.05,5,'target',va='center',fontsize=9)
    ax.set_ylabel('Legitimate logins challenged (%)'); ax.set_xlabel('Month of the test period')
    ax.legend(frameon=False,fontsize=9,ncol=2); plt.tight_layout(); plt.savefig(f'{fd}/fig{num}_monthly_{name[:-2]}.png',dpi=300); plt.close()
PZ=json.load(open('poison.json')); LR=['lgbm','mlp','hf']
def curv(sec,rule,kind,m):
    return np.mean([x[m] for k,x in PZ[sec].items() if k.split('|')[0] in LR and k.split('|')[1]==rule and '|'.join(k.split('|')[3:])==kind])
J=[j for j in PZ['curve_J'] if j>0]
fig,ax=plt.subplots(figsize=(7.0,4.2))
for rule,lab,c in (('ACI','Mondrian+ACI','C3'),('Rolling window (500)','Rolling window','C4'),('Monthly recalibration','Monthly recalibration','C2'),('BAS (cap: all)','BAS','C0')):
    ax.plot(J,[curv('curve',rule,f'P1|{j}','S2_1') for j in J],'-',color=c,marker='o',ms=3.5,lw=1.8,label=lab+', realistic poison')
    if rule!='BAS (cap: all)': ax.plot(J,[curv('curve',rule,f'inf|{j}','S2_1') for j in J],':',color=c,lw=1.6,label=lab+', upper bound (+inf)')
ax.set_xscale('log'); ax.set_ylim(0,1.0); ax.set_xlabel('Poisoned events J (log scale)'); ax.set_ylabel('S2 attacks challenged, next day')
ax.legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(0.5,-0.2),ncol=2); plt.tight_layout(); plt.savefig(f'{fd}/fig3_poison_curve.png',dpi=300); plt.close()
fig,ax=plt.subplots(figsize=(7.0,4.0))
def sd(rule,kind):
    v=[np.array(x['S2_day']) for k,x in PZ['sustained'].items() if k.split('|')[0] in LR and k.split('|')[1]==rule and '|'.join(k.split('|')[3:])==kind]; return np.mean(v,axis=0)
for rule,kind,lab,ls,c in (('ACI','none','Mondrian+ACI, no attack','-','0.6'),('ACI','P1|7','Mondrian+ACI, attacked','-','C3'),('BAS (cap: all)','none','BAS, no attack','--','0.6'),('BAS (cap: all)','P1|7','BAS, attacked','-','C0')):
    y=sd(rule,kind); ax.plot(range(1,len(y)+1),y,ls,color=c,marker='o',ms=3.5,lw=1.8,label=lab)
ax.axvspan(0.5,7.5,color='0.92',zorder=0); ax.set_ylim(0,1.0); ax.set_xlabel('Day (attack during days 1-7, shaded)'); ax.set_ylabel('Share of S2 attacks challenged')
ax.legend(frameon=False,fontsize=9,loc='lower right'); plt.tight_layout(); plt.savefig(f'{fd}/fig4_sustained.png',dpi=300); plt.close()
print('figures written to',fd)
