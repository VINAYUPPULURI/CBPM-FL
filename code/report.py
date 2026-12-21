from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from textwrap import fill
D=Path('results/final_review')
Path('results/figures').mkdir(exist_ok=True)
a=pd.read_csv(D/'every_round.csv')
t=pd.read_csv(D/'tests.csv')
m=pd.read_csv(D/'membership.csv')
budget=pd.read_csv(D/'privacy.csv')
e=a.query("flip==1 and t==20")
main=['Proposed','FedAvg','FedProx','FedDyn']
other=['FedAvgM','FedVal','FLTrust','Zeno','LSHFed','FedHybrid','Reference','ReferenceM','Plane','Plane-M']
order=main+other
name={'Proposed':'Proposed','NB':'N-BaIoT','CIC':'CICIoT2023','Skew':'Non-IID'}
metrics=['accuracy','precision','recall','macro']
ink='#142E46';teal='#00786D';red='#AD4433';grey='#4E6171'
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#B5C2C9','text.color':ink,'ytick.color':grey,'xtick.color':grey})
doc=PdfPages('results/Experiment report.pdf')
def txt(x,y,s,size=10,color=ink,b=False,align='left'):
    return fig.text(x,1-y,s,fontsize=size,color=color,fontweight='bold' if b else 'normal',va='top',ha=align,linespacing=1.4)
def para(y,s):txt(.065,y,fill(s,97),10,grey)
def head(y,s):txt(.065,y,s,13,teal,True)
def page(i,title,subtitle):
    global fig
    fig=plt.figure(figsize=(8.5,11))
    txt(.065,.04,'FEDERATED INTRUSION DETECTION     /     EXPERIMENTAL RESULTS',9,teal,True)
    txt(.935,.04,'%02d     /     10'%i,9,grey,True,'right')
    txt(.065,.075,title,20,ink,True)
    txt(.065,.12,subtitle,10,grey)
    fig.add_artist(Line2D([.065,.935],[.055,.055],transform=fig.transFigure,color='#BFD4D7',lw=.7))
    txt(.065,.955,f'Binary classification     /     {12 if i>=9 else 24} paired seeds     /     2 datasets     /     Exploratory internal evaluation',8,grey)
def table(y,labels,rows,widths=None,h=.029,sz=9):
    ax=fig.add_axes([.065,1-y-h*(len(rows)+1),.87,h*(len(rows)+1)])
    ax.axis('off')
    tb=ax.table(cellText=rows,colLabels=labels,colWidths=widths,cellLoc='right',colLoc='right',bbox=[0,0,1,1])
    tb.auto_set_font_size(False);tb.set_fontsize(sz)
    for (i,j),cell in tb.get_celld().items():
        focus=i>0 and 'Proposed' in rows[i-1]
        cell.set_linewidth(0)
        cell.set_facecolor(ink if i==0 else '#D9F0EA' if focus else '#F0F5F7' if i%2 else 'white')
        cell.set_text_props(color='white' if i==0 else ink,weight='bold' if not i or focus else 'normal',ha='left' if j==0 else 'right')
def end():
    doc.savefig(fig)

    plt.close(fig)
page(1,'Class-balanced weighting under label errors','Round 20   /   Six or twelve clients   /   Three Gaussian noise levels   /   IID and non-IID allocations')
head(.17,'Where the proposed rule improves detection')
para(.205,'One third of the clients received about 60% inverted training labels. All methods used the same records, initial model and evaluation panel within each seed. The table averages macro F1 equally across the twelve settings per dataset. The last column is the proposed rule minus each method in points.')
r=e.groupby(['method','dataset']).macro.mean().unstack()*100
r['mean']=r.mean(axis=1)
r['gap']=r.loc['Proposed','mean']-r['mean']
r.loc[order].to_csv(D/'benchmark.csv')
table(.311,['Method','N-BaIoT (%)','CICIoT2023 (%)','Mean (%)','Gap (pts)'],[[k,*[f'{v:.3f}' for v in r.loc[k,['NB','CIC','mean']]],f"{r.loc[k,'gap']:+.3f}"] for k in order],[.239,.19,.22,.18,.171],.025)
head(.722,'What the comparisons establish')
prim=t[t.family=='primary']
para(.763,f"Against FedAvg and FedProx, {prim.both_holm.sum()} of 48 paired contrasts passed both tests with Holm correction across 48. With correction across all {len(t)} final performance contrasts, {prim.both_all.sum()} passed. Differences ranged from {prim.delta.min():.3f} to {prim.delta.max():.3f} points. These tests quantify variation across training seeds on fixed test panels.")
para(.851,f"Leaders by mean F1 were {r.NB.idxmax()} (N-BaIoT) and {r.CIC.idxmax()} (CICIoT2023). Reference and ReferenceM train only on the trusted sample. Plane and Plane-M are earlier designs rerun here. All paper-based baselines are adaptations to a common detector and privacy mechanism.")
end()
page(2,'Detection by dataset and allocation','Round 20   /   Percentages averaged over the six combinations of client count and noise')
rows=[]
for ds in ['NB','CIC']:
    head(.165 if ds=='NB' else .493,name[ds])
    block=[]
    for part in ['IID','Skew']:
        z=e[(e.dataset==ds)&(e.split==part)].groupby('method')[metrics].mean()*100
        for key in main:
            block.append([key,name.get(part,part),*[f'{v:.3f}' for v in z.loc[key]]])
            rows.append([ds,part,key,*z.loc[key]])
    table(.204 if ds=='NB' else .532,['Method','Split','Accuracy','Precision','Recall','Macro F1'],block,[.19,.13,.17,.17,.15,.19],.027)
pd.DataFrame(rows,columns=['dataset','split','method',*metrics]).to_csv(D/'classification_percent.csv',index=False)
head(.81,'Clean-label control')
clean=a.query("t==20 and flip==0").groupby(['method','dataset']).macro.mean().unstack()*100
para(.85,f"With six clients and b = 4, clean N-BaIoT macro F1 was {clean.NB.Proposed:.3f}% versus {clean.NB.FedAvg:.3f}% for FedAvg. On clean CICIoT2023 the proposed rule scored {clean.CIC.Proposed:.3f}%, FedAvg {clean.CIC.FedAvg:.3f}% and FedDyn {clean.CIC.FedDyn:.3f}%. All test panels are balanced. Precision treats an attack as positive.")
end()
page(3,'Privacy, training duration and influence','Each line averages both allocations and both client counts for the proposed rule.')
for j,ds in enumerate(['NB','CIC']):
    for i,metric in enumerate(['macro','jain']):
        ax=fig.add_axes([.135+.455*j,.638-i*.229,.34,.156])
        sub=a[(a.dataset==ds)&(a.method=='Proposed')&(a.flip==1)]
        for b,c in zip([2,4,8],[teal,red,'#6250A5']):
            z=sub[sub.b==b].groupby('t')[metric].mean()
            ax.plot(z.index,z*(100 if i==0 else 1),lw=1.75,color=c,label=f'b = {b}')
        ax.grid(axis='y',alpha=.18);ax.set_xticks([1,5,10,15,20])
        if not i:ax.set_title(name[ds],weight='bold')
        if i:ax.set_xlabel('Round')
        if not j:ax.set_ylabel('Macro F1 (%)' if not i else 'Jain index')
        if i==0 and j==0:ax.legend(frameon=False,fontsize=7,loc='lower right')
head(.657,'Single-run zCDP conversion at δ = 0.000001')
z=budget.query('clients==6').pivot(index='b',columns='round',values='epsilon')
table(.697,['Base noise b','ε at 5 rounds','ε at 10 rounds','ε at 20 rounds'],[[str(b),*[f'{z.loc[b,k]:.3f}' for k in (5,10,20)]] for b in (2,4,8)],h=.024)
g=e[e.method=='Proposed']
para(.816,f"Jain’s index averaged {g.jain.mean():.3f} at round 20. The Jain floor constrains the index to at least 0.70. Affected clients received {100*g.affected_weight.mean():.2f}% of current weight, compared with 33.33% under FedAvg. This measures influence before momentum, not equal detection rates. Larger b lowers the privacy bound. Noise also changes the server’s weighting and momentum filter.")
end()
page(4,'Which components matter?','Ablations at round 20   /   Six clients   /   b = 4   /   Four dataset and allocation pairs')
head(.17,'Full rule minus each variant in macro F1 points')
q=t.query("family=='ablation'")
labels={'NoProgress':'Remove progress, history and gate','NoRescue':'Remove weaker-class score','NoHistory':'Remove history','NoBalance':'Remove balance penalty','NoGate':'Remove noise gate','NoFloor':'Remove fairness constraint','NoMomentum':'Remove momentum','NoShrink':'Keep all past momentum','Uniform':'Use uniform weights','HalfRescue':'Halve weaker-class term','DoubleRescue':'Double weaker-class term','HalfHistory':'Halve history term','DoubleHistory':'Double history term'}
rows=[]
for key,label in labels.items():
    block=q[q.right=='F_'+key]
    rows.append([label,f'{block.delta.mean():+.3f}',str(sum(block.delta>0)),str(sum(block.both_holm&(block.delta>0))),str(sum(block.both_holm&(block.delta<0)))])
table(.214,['Variant','Mean gap','Higher','Supported +','Supported −'],rows,[.405,.14,.11,.175,.17],.027,8.7)
para(.615,'Higher counts the settings where the full rule has a higher mean. The last two columns count positive and negative gaps passing both paired tests after Holm correction over 52 comparisons. Each count is out of four. A positive mean alone does not establish that a component helps.')
head(.727,'What can be attributed to weighting?')
uniform=q[q.right=='F_Uniform']
momentum=q[q.right=='F_NoMomentum']
para(.769,f"The full rule beat uniform weighting in {sum(uniform.delta>0)} of four means. Both adjusted tests supported {sum(uniform.both_holm&(uniform.delta>0))} gains. Removing momentum reduced mean F1 in {sum(momentum.delta>0)} settings. FedAvg comparisons include the effects of momentum and access to trusted labels.")
import json
H,L,M=json.load(open('results/locked.json'))['parameters']
para(.858,f'Eight combinations of history coefficient, imbalance penalty and momentum were scored on separate development panels. The selected values were {H:g}, {L:g} and {M:.2f}. The validation scores are available in validation.csv.')
end()
page(5,'Validation and limits','Interpretation of the final experiment and the earlier design iterations')
near={row['dataset']:row['within_01'] for row in json.loads(Path('results/final_splits.json').read_text())['audit']}
probe_mean=m[(m.method=='Proposed')&(m.flip==1)].AUC.mean()
for y,h,s in [
(.166,'01   Data separation','Each dataset uses 12,288 training, 1,024 trusted reference and 4,096 test rows. N-BaIoT holds out devices 2 and 3. CICIoT2023 holds out rounded feature groups because device identifiers are unavailable. Reference-only scaling, duplicate checks and a 0.001 near-match exclusion produced no exact overlap across roles.'),
(.321,'02   Residual dependence',f'At the looser 0.01 threshold, {near["NB"]} N-BaIoT and {near["CIC"]} CICIoT2023 test rows were near main training or reference rows. Related flows can remain. Preliminary experiments reused groups before a split correction. The final study is internal validation, not an external deployment test.'),
(.47,'03   Statistical interpretation','The analysis pairs training seeds and uses two-sided paired t and exact Wilcoxon signed-rank tests. Holm adjustments apply separately to each test. Undefined paired t-tests cannot count as gains. Intervals cover seed variation only. The pooled analysis averages settings inside each seed. The signed-rank interpretation assumes symmetric differences.'),
(.619,'04   What the privacy claim covers','The ideal Gaussian bound covers one training transcript with fixed preprocessing and record assignments. It excludes the trusted panel, tuning, diagnostics and repeated runs. All private uploads follow two noisy steps. The largest ε is a weak bound. The simulator is not a certified production privacy system.'),
(.768,'05   Membership diagnostic',f"The loss-based membership probe averaged AUC {probe_mean:.4f} for the proposed rule under corruption. Both tests detected departures from 0.5 in {sum((m.wilcoxon_holm<.05)&(m.paired_t_holm<.05))} of 84 settings across methods. Fixed member and nonmember panels can introduce stable differences. A reversed ranking can exploit AUC below 0.5. This probe cannot certify privacy.")]:
    head(y,h);para(y+.038,s)
end()

from matplotlib.transforms import Bbox
from scipy.stats import t as student
def export_paper_figures(last, output):
    # IEEEtran scales the 252-point plot to a 251.06-point column.
    # Compensate for the scaling to give 8-point type in the final PDF.
    from matplotlib import font_manager
    font = 'Times New Roman'
    mac_font = Path('/System/Library/Fonts/Supplemental/Times New Roman.ttf')
    if mac_font.is_file():
        font_manager.fontManager.addfont(mac_font)
    installed={entry.name for entry in font_manager.fontManager.ttflist}
    font=next(f for f in (font,'Liberation Serif','DejaVu Serif') if f in installed)
    if font!='Times New Roman':
        print('Figure font fallback:',font,'(install Times New Roman for IEEE output)')

    data = last.groupby(['dataset', 'rate', 'seed', 'method']).F1.mean().unstack()
    datasets = {'NB': 'N-BaIoT', 'CIC': 'CICIoT2023'}
    styles = [
        ('Proposed', teal, 'o', '-', 'CBPM-FL'),
        ('F_Uniform', '#734696', 's', '--', 'Uniform'),
        ('FedDyn', '#CE610A', '^', '-.', 'FedDyn'),
        ('FedAvg', ink, 'D', ':', 'FedAvg'),
    ]
    def interval(groups):
        return groups.sem() * student.ppf(.975, groups.count() - 1)

    with plt.rc_context():
        # Keep the report's colors and typography separate from the paper.
        plt.rcdefaults()
        plt.rcParams.update({
            'font.family': font, 'font.size': 8.03, 'axes.titlesize': 8.03,
            'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
            'axes.linewidth': .5, 'xtick.major.size': 2, 'ytick.major.size': 2,
            'xtick.major.pad': 2, 'ytick.major.pad': 2, 'legend.frameon': False,
            'legend.handlelength': 1.6, 'legend.columnspacing': 1.1, 'legend.handletextpad': .4,
        })
        chart, axes = plt.subplots(1, 2, figsize=(3.5, 2))
        chart.subplots_adjust(left=.135, right=.985, bottom=.32, top=.88, wspace=.33)
        for axis, ds in zip(axes, datasets):
            for method, color, marker, line, label in styles:
                groups = data.loc[ds, method].groupby('rate')
                means = groups.mean()
                axis.errorbar(means.index, means, yerr=interval(groups), color=color,
                              marker=marker, ls=line, lw=.85, ms=3, capsize=1.6,
                              elinewidth=.65, label=label)
            axis.set_xticks([0, 20, 40, 60])
            axis.set_title(datasets[ds], pad=4)
            axis.grid(axis='y', alpha=.26, lw=.5)
        chart.text(.019, .60, 'Macro F1 (%)', ha='center', va='center', rotation=90)
        chart.text(.5, .135, 'Labels inverted at affected clients (%)', ha='center')
        chart.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc='lower center', borderaxespad=0)
        chart.savefig(output / 'corruption.pdf')
        plt.close(chart)

        chart, axis = plt.subplots(figsize=(3.5, 1.72))
        chart.subplots_adjust(left=.155, right=.975, bottom=.25, top=.85)
        gap = data.Proposed - data.F_Uniform
        for ds, offset, marker, color in [('NB', -.11, 'o', ink), ('CIC', .11, 's', teal)]:
            groups = gap.loc[ds].groupby('rate')
            axis.errorbar(groups.mean(), np.arange(4) + offset, xerr=interval(groups),
                          fmt=marker, color=color, ms=3.5, lw=1, capsize=2, label=datasets[ds])
        axis.axvline(0, color=grey, lw=.65, ls='--')
        axis.grid(axis='x', alpha=.26, lw=.5)
        axis.set_yticks(range(4), ['0%', '20%', '40%', '60%'])
        axis.set_ylabel('Labels inverted', labelpad=2)
        axis.set_ylim(3.55, -.55)
        axis.set_xlabel('Adaptive minus uniform macro F1 (percentage points)', labelpad=3)
        chart.legend(loc='upper center', ncol=2, borderaxespad=0)
        chart.savefig(output / 'weighting.pdf')
        plt.close(chart)

def export(label,y1,y2):
    fig.savefig('results/figures/'+label+'.pdf',bbox_inches=Bbox.from_extents(.41,11*(1-y2),8.09,11*(1-y1)))
def latex(file,caption,labels,rows):
    bs=chr(92)
    lines=[bs+'begin{table*}[t]',bs+'centering',bs+'caption{'+caption+'}',bs+'label{tab:'+file+'}',bs+'small',bs+'begin{tabular}{l'+'r'*(len(labels)-1)+'}',bs+'hline']
    for j,row in enumerate([labels]+rows):
        lines+=[' & '.join(row).replace('%',bs+'%').replace('−','-')+' '+bs*2]
        if j==0:lines+=[bs+'hline']
    lines.extend([bs+'hline',bs+'end{tabular}',bs+'end{table*}'])
    Path('results/figures/'+file+'.tex').write_text('\n'.join(lines)+'\n')
s=pd.read_csv(D/'stress_summary.csv')
q=pd.read_csv(D/'stress_tests.csv').query('t==40')
p=pd.read_csv(D/'weighting.csv').iloc[0]
raw=pd.read_csv('results/extension.csv.gz',usecols=['dataset','rate','method','t','seed','tp','tn','fp','fn','k'])
raw['F1']=100*(raw.tp/(2*raw.tp+raw.fp+raw.fn)+raw.tn/(2*raw.tn+raw.fp+raw.fn))
last=raw[raw.t==40]
page(6,'Label corruption on the stricter test panel','40 rounds    /    6 and 24 clients    /    IID and non-IID    /    Gaussian multiplier 4')
styles=[('Proposed',teal,'o','-'),('F_Uniform','#734696','s','--'),('FedDyn','#CE610A','^','-.'),('FedAvg',ink,'D',':')]
for j,ds in enumerate(['NB','CIC']):
    ax=fig.add_axes([.137+j*.453,.583,.335,.20])
    for method,color,mk,ls in styles:
        series=last[(last.dataset==ds)&(last.method==method)].groupby(['rate','seed']).F1.mean().groupby('rate')
        z=series.mean()
        ax.errorbar(z.index,z,yerr=series.sem()*student.ppf(.975,23),marker=mk,ms=4,ls=ls,lw=1.55,color=color,label=method.replace('F_Uniform','Uniform'),capsize=2)
    ax.set_xticks([0,20,40,60]);ax.set_title(name[ds],weight='bold')
    ax.set_xlabel('Labels inverted at affected clients (%)')
    ax.set_ylabel('Macro F1 (%)');ax.grid(axis='y',alpha=.25)
fig.legend(*ax.get_legend_handles_labels(),loc='center',bbox_to_anchor=(.51,.505),ncol=4,frameon=False)
export_paper_figures(last, Path('results/figures'))
labels=['Dataset','Inverted','Proposed','Uniform','FedAvg','FedProx','FedDyn']
rows=[]
for ds in ['NB','CIC']:
    for rate in [0,20,40,60]:
        sub=s[(s.dataset==ds)&(s.rate==rate)].set_index('method')
        rows.append([name[ds],f'{rate}%',*[f'{100*sub.loc[v,"macro"]:.3f}' for v in ['Proposed','F_Uniform','FedAvg','FedProx','FedDyn']]])
table(.533,labels,rows,[.17,.125,.155,.135,.135,.14,.14],.028)
latex('corruption_table','Mean macro F1 (percent) at round 40 on the strict panel. Corruption applies to one third of clients. Uniform retains the proposed momentum filter.',labels,rows)
para(.811,'Each rate applies to the same randomly selected third of clients. Error bars give pointwise 95% intervals across paired training seeds. FedProx is included in the table. The two axes use different scales. Each test set contains 1,024 benign and 1,024 attack records.')
para(.885,'The stricter panel excludes close matches to the original test and development records. Its scores and those on page 1 describe different test populations.')
end()
page(7,'What adaptive weights contribute','Proposed minus comparator    /    Macro F1 percentage points    /    Round 40')
head(.17,'Adaptive versus equal weights with the same momentum filter')
para(.207,f"Across the 32 settings, the mean difference was {p.delta:+.3f} points (95% CI {p.low:+.3f} to {p.high:+.3f}). The proposed method led in {int(p.wins)} of 24 seed averages. Paired t p = {p.paired_t:.2g} and exact signed-rank p = {p.wilcoxon:.2g}. Each seed contributes one average.")
gap=last[last.method.isin(['Proposed','F_Uniform'])].groupby(['dataset','rate','seed','method']).F1.mean().unstack()
gap=gap.Proposed-gap.F_Uniform
ax=fig.add_axes([.20,.485,.70,.207])
for j,ds in enumerate(['NB','CIC']):
    groups=gap.loc[ds].groupby('rate')
    z=groups.mean()
    ax.errorbar(z,np.arange(4)+(.10 if j else -.10),xerr=groups.sem()*student.ppf(.975,23),fmt='s' if j else 'o',color=teal if j else ink,label=name[ds],capsize=3)
ax.axvline(0,color=grey,lw=.9,ls='--');ax.grid(axis='x',alpha=.21)
ax.set_yticks(range(4),['0%','20%','40%','60%']);ax.set_ylabel('Labels inverted')
ax.set_ylim(3.55,-.55);ax.set_xlabel('Adaptive minus uniform macro F1 (points, 95% CI)')
ax.legend(loc='upper right',frameon=False)
rows=[]
for key,title in [('FedAvg','FedAvg'),('FedProx','FedProx'),('FedDyn','FedDyn'),('F_Uniform','Equal weights'),('F_NoProgress','No progress chain'),('F_NoRescue','Omit weak class'),('F_NoHistory','Omit history'),('F_NoBalance','Omit balance penalty')]:
    b=q[q.baseline==key]
    rows.append([title,str(len(b)),f'{b.delta.mean():+.3f}',str(sum(b.delta>0)),str(sum(b.both&(b.delta>0))),str(sum(b.both&(b.delta<0)))])
labels=['Comparator','Settings','Mean gap','Higher','Sig. gains','Sig. losses']
table(.59,labels,rows,[.292,.12,.143,.115,.16,.17],.0265)
latex('ablation_table','Paired macro F1 differences in points at round 40. Significant counts require both Holm-adjusted tests. Component exclusions use 24 clients and 60 percent corruption.',labels,rows)
para(.851,'The last four rows use 24 clients and 60% inversion. The progress ablation removes the score, its history and the variance gate together. Both tests must pass after correction over 288 comparisons. Intervals are pointwise.')
end()
page(8,'Training duration and privacy cost','Stricter panel    /    Proposed method    /    Average across four label conditions and both allocations')
a2=raw[raw.method=='Proposed']
for j,ds in enumerate(['NB','CIC']):
    ax=fig.add_axes([.133+j*.45,.58,.34,.213])
    for k,c,ls in [(6,ink,'--'),(24,teal,'-')]:
        curve=a2[(a2.dataset==ds)&(a2.k==k)].groupby('t').F1.mean()
        ax.plot(curve.index,curve,label=f'{k} clients',color=c,ls=ls,lw=1.75)
    ax.grid(axis='y',alpha=.25);ax.set_title(name[ds],weight='bold')
    ax.set_xticks([1,10,20,30,40]);ax.set_xlabel('Communication round');ax.set_ylabel('Macro F1 (%)')
    ax.legend(loc='lower right',fontsize=8,frameon=False)
export('duration',.16,.48)
h=pd.read_csv(D/'scale.csv')
v=h[h.variable=='t'].set_index('dataset')
para(.484,f"From round 20 to 40 the mean change was {v.loc['NB','delta']:+.3f} points on N-BaIoT and {v.loc['CIC','delta']:+.3f} on CICIoT2023. At fixed sample size, going from 6 to 24 clients also quadruples the standard deviation of noise per local gradient coordinate.")
head(.588,'Record privacy for one training transcript')
rows=[]
for b,T in [(2,20),(4,20),(4,40),(8,20)]:
    x=budget[(budget.clients==6)&(budget.b==b)&(budget['round']==T)].iloc[0]
    rows.append([str(b),str(T),*[f'{x[col]:.3f}' for col in ['rho','epsilon','GDP_eps_1e6','GDP_eps_1e8']]])
table(.629,['Noise','Rounds','ρ','zCDP ε, 10⁻⁶','GDP ε, 10⁻⁶','GDP ε, 10⁻⁸'],rows,[.12,.13,.10,.225,.215,.21],.029)
para(.799,'The column headings specify δ. The Gaussian DP conversion gives a tighter upper bound for the same noise. Doubling the rounds at b = 4 raises privacy cost. Each run assumes a fixed training partition and two noisy steps per round. Repeated runs require composition.')
para(.884,'Source for Gaussian composition and conversion: Dong, Roth and Su, Gaussian Differential Privacy, Corollary 2.13 and Section 3. See README.md for the assumptions and formula.')
end()

rows=[]
for ds in ('NB','CIC'):
    for rate in (0,20,40,60):
        v=s[(s.dataset==ds)&(s.rate==rate)&(s.method=='Proposed')].iloc[0]
        rows.append([name[ds],f'{rate}%',*[f'{100*v[m]:.2f}' for m in ['accuracy','precision','recall','macro','fpr']],f'{v.jain:.3f}'])
latex('detection_table','Proposed method at round 40 on the strict panel. Detection metrics are percentages. The Jain index measures aggregation weights. Rates apply to affected clients.', ['Dataset','Inverted','Accuracy','Precision','Recall','Macro F1','FPR','Jain'],rows)
vi=pd.read_csv(D/'table_vi.csv')
vs=pd.read_csv(D/'table_vi_tests.csv')
headers=['Method','NB IID','NB skew','CIC IID','CIC skew','Mean']
def virows(panel,arm):
    df=vi[(vi.panel==panel)&(vi.arm==arm)]
    return [[row.method.replace('F_Uniform','Uniform'),*[f'{v:.3f}' for v in row[3:]]] for row in df.itertuples(index=False)]
def printvi(panel,arm,y,step):
    table(y,headers,virows(panel,arm),[.225,.15,.16,.15,.17,.145],step,9)
def latextable(panel,file,caption):
    rows=[]
    for arm,title in [('offline','Original splits'),('holdout','Stricter holdouts')]:
        rows.append([title]+['']*5)
        rows+=virows(panel,arm)
    latex(file,caption+' NB denotes N-BaIoT and CIC denotes CICIoT2023. Skew is non-IID. The last column averages all four settings.',headers,rows)
orig='Original Table VI'
page(9,'Table VI comparison on the AQA-FL splits','Macro F1 (%)    /    Round 10    /    6 clients    /    12 paired seeds    /    Privacy noise disabled')
head(.168,'Original splits')
printvi(orig,'offline',.21,.028)
head(.459,'Stricter holdouts')
printvi(orig,'holdout',.501,.028)
head(.674,'How to read these results')
para(.716,'NB denotes N-BaIoT and CIC denotes CICIoT2023. Skew is a 25% versus 75% attack split. Two clients each had 307 of 512 labels inverted. Each mean weights the four settings equally. The original study supplied the saved baseline runs. Assignment identifiers link these runs to the processed panels.')
z=vs[(vs.panel==orig)&(vs.cell=='mean')&(vs.baseline=='AQA-FL')].set_index('arm')
para(.812,f"Proposed minus AQA-FL was {z.loc['offline','delta']:+.3f} points on the original splits and {z.loc['holdout','delta']:+.3f} on stricter holdouts. {int(z.both.sum())} of {len(z)} comparisons passed both Holm-adjusted tests. The new detector uses a bounded feature map and labeled reference data. This comparison measures whole systems. Page 10 holds the detector fixed.")
end()
latextable(orig,'table_vi','Offline binary IDS comparison on the original AQA-FL Table VI assignments. Mean macro F1 (percent) at round ten over 12 paired seeds. Two of six clients had about 60 percent inverted labels. Baseline scores use saved AQA-FL study runs. Methods differ in architecture and reference access.')
page(10,'Private comparison on the same assignments','Macro F1 (%)    /    Round 10    /    6 clients    /    12 paired seeds    /    Gaussian multiplier 4')
head(.162,'Original splits')
printvi('Shared private','offline',.201,.0215)
head(.477,'Stricter holdouts')
printvi('Shared private','holdout',.515,.0215)
para(.798,'All methods use the same bounded logistic detector, starting parameters and two noisy steps per client per round. The reference is available to methods that require it. Uniform keeps the proposed momentum filter. Each method uses independent noise.')
para(.873,'LSHFed uses the closest half by Hamming distance with fractional weights for cutoff ties. See papers.md for adaptations, table_vi.csv for means and table_vi_tests.csv for paired tests.')
end()
latextable('Shared private','table_vi_private','Shared detector with Gaussian multiplier 4. Mean macro F1 (percent) at round ten over 12 paired seeds. Two of six clients had about 60 percent inverted labels.')
doc.close()
