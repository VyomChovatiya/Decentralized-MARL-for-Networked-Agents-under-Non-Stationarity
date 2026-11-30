"""Rebuild the completed-sweep PDF without changing experiment artifacts.

python scripts/build_completed_sweep_report.py --prepare  # numpy, matplotlib
python scripts/build_completed_sweep_report.py --pdf      # reportlab, pypdf
Intermediate data: tmp/pdfs/completed_sweep. Final PDF: output/pdf.
"""
import argparse,csv,hashlib,itertools,json,math
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'results/full_consensus_sweep_2026_11_28'
B=ROOT/'tmp/pdfs/completed_sweep';OUT=ROOT/'output/pdf'
ALGS=['ippo','independent_ppo','networked_ppo','bayesg_temporal','bayesg_adaptive']
AN=['IPPO','Independent PPO','Networked PPO','Temporal BayesG','Adaptive BayesG']
AC=['IP','IN','NP','TB','AB']
TOPS=['ring','grid','erdos_renyi','scale_free','watts_strogatz','sbm','regular']
TN=['Ring','Grid','Erdos-Renyi','Scale-free','Watts-Strogatz','SBM','Regular']
REGS=['no_shock','reward_redistribution','sensor_spoofing','stealthy_action','transient','migrating','contagious','topology_churn']
RN=['No shock','Reward redistribution','Sensor + action corruption','Action-only corruption','Transient corruption','Migrating corruption','Contagious corruption','Topology churn']
RC=['None','Reward','Sensor','Action','Transient','Migrate','Spread','Churn']
SEEDS=[42,50,67,69,420]
COLORS=['#7b8799','#ae651e','#2973b5','#7654a3','#009c87']
def dump(n,v):(B/n).write_text(json.dumps(v,indent=2))
def csvout(n,rows):
 with (B/n).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prepare():
 import numpy as np
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 B.mkdir(parents=True,exist_ok=True);(B/'charts').mkdir(exist_ok=True)
 jobs=[json.loads(l) for l in (SRC/'focused_jobs.jsonl').read_text().splitlines()];progress=json.loads((SRC/'progress.json').read_text())
 assert progress['state']=='completed' and progress['completed']==7650 and progress['failed']==0
 expected={j['key'] for j in jobs};assert len(jobs)==len(expected)==7650
 done={r['key']:r for r in csv.DictReader((SRC/'focused_summary.csv').open()) if r['state']=='completed'}
 assert set(done)==expected
 idx=np.array(list(itertools.product(range(5),repeat=5)))
 def ci(vals):
  v=np.array(vals);lo,hi=np.quantile(v[idx].mean(1),[.025,.975]);return [float(v.mean()),float(lo),float(hi)]
 rows=[];curves={};groups=defaultdict(dict);hashes=[];provenance=set()
 for j in jobs:
  key=j['key'];p=SRC/'runs'/key/'metrics.json';raw=p.read_bytes();m=json.loads(raw);cfg=j['config'];assert len(m['returns'])==100
  assert m['seed']==cfg['seed'] and m['algorithm']==cfg['algorithm']
  reg='no_shock' if cfg['selection_mode']=='none' and cfg['shock_regime']!='topology_churn' else cfg['shock_regime']
  x=np.array(m['eval_episodes_x']);y=np.array(m['eval_returns']);assert list(x)==list(range(10,101,10))
  for k in ['mean_return','eval_final_return','avg_communication_cost']:
   assert math.isclose(float(done[key][k]),m[k],rel_tol=1e-10,abs_tol=1e-9)
  late=y[x>=50];rh=m['reward_history'];loss=m['loss_history']
  r=dict(id=f'R{len(rows)+1:05}',key=key,topology=m['topology'],agents=m['num_agents'],algorithm=m['algorithm'],regime=reg,selection=cfg['selection_mode'],seed=m['seed'],late=float(late.mean()),final=float(y[-1]),area=float(np.trapezoid(late,x[x>=50])),train=m['mean_return'],learning=float(m['eval_learning_returns'][-1]),latency=m['adaptation_latency'],instability=m['instability_index'],drop=m['shock_drop'],cost=m['avg_communication_cost'],seconds=m['wall_time_sec'],success=float(np.mean(np.array(m['eval_successes'])[x>=50])),steps=sum(m['episode_lengths']),parameters=m['param_count'],conservation=max(v['conservation_error'] for v in rh),transfers=sum(sum(abs(t) for t in v['transfers']) for v in rh),change=float(np.mean([l.get('change_score',0) for l in loss])))
  rows.append(r);curves[key]={'eval':y.tolist(),'train':m['returns'],'cost':m['comm_costs'],'change':[l.get('change_score',0) for l in loss]}
  g=tuple(r[k] for k in ['topology','agents','regime','selection','algorithm']);groups[g][r['seed']]=r
  hashes.append({'key':key,'metrics_sha256':hashlib.sha256(raw).hexdigest(),'config_hash':j['config_hash']});provenance.add((m['provenance']['git_sha'],m['provenance']['git_dirty']))
  if len(rows)%1000==0:print('Read',len(rows),flush=True)
 assert all(set(v)==set(SEEDS) for v in groups.values())
 stats=[]
 for g,ss in sorted(groups.items()):
  q=dict(zip(['topology','agents','regime','selection','algorithm'],g));q['n']=5
  for metric in ['late','final','area','train','learning','cost','seconds','latency','instability','drop','success','parameters','change']:
   vals=[ss[s][metric] for s in SEEDS];q[metric]=ci(vals);q[metric+'_sd']=float(np.std(vals,ddof=1))
  stats.append(q)
 contexts=defaultdict(dict)
 for g,ss in groups.items():contexts[g[:4]][g[4]]=ss
 pairs=[]
 for ctx,aa in sorted(contexts.items()):
  for a,b in itertools.combinations(sorted(aa),2):
   p=dict(zip(['topology','agents','regime','selection'],ctx));p.update(a=a,b=b,n=5)
   for metric in ['late','final','area','cost','latency','seconds']:
    p[metric]=ci([aa[a][s][metric]-aa[b][s][metric] for s in SEEDS])
   pairs.append(p)
 aggregate={}
 for by,ix in [('topology',0),('agents',1),('regime',2)]:
  for base in ['bayesg_temporal','networked_ppo','ippo','independent_ppo']:
   bins=defaultdict(list)
   for ctx,aa in contexts.items():
    if base not in aa:continue
    bins[ctx[ix]].append([aa['bayesg_adaptive'][s]['late']-aa[base][s]['late'] for s in SEEDS])
   aggregate[by+'_'+base]=[{'label':label,'ci':ci(np.array(v).mean(0)),'contexts':len(v),'positive':int((np.array(v).mean(1)>0).sum())} for label,v in sorted(bins.items(),key=lambda t:str(t[0]))]
 # Selection comparisons retain exact context and matched seed pairing.
 selections=[]
 for t in ['scale_free','sbm']:
  for n in [10,20,30,40,50]:
   for reg in ['reward_redistribution','stealthy_action']:
    for a in ALGS:
     for sel in ['hubs','boundary']:
      u=groups[(t,n,reg,sel,a)];v=groups[(t,n,reg,'random',a)]
      selections.append(dict(topology=t,agents=n,regime=reg,algorithm=a,selection=sel,ci=ci([u[s]['late']-v[s]['late'] for s in SEEDS])))
 dump('runs.json',rows);dump('groups.json',stats);dump('pairs.json',pairs);dump('aggregate.json',aggregate);dump('selections.json',selections)
 csvout('completed_runs.csv',rows)
 csvout('configuration_summary.csv',[{k:(json.dumps(v) if isinstance(v,list) else v) for k,v in r.items()} for r in stats])
 csvout('paired_comparisons.csv',[{k:(json.dumps(v) if isinstance(v,list) else v) for k,v in r.items()} for r in pairs])
 dump('provenance.json',{'completion_utc':progress['updated_at'],'jobs':7650,'configurations':len(stats),'pairs':len(pairs),'seed_order':SEEDS,'git_revisions_dirty_flags':sorted(provenance),'inputs_sha256':{n:hashlib.sha256((SRC/n).read_bytes()).hexdigest() for n in ['focused_jobs.jsonl','focused_summary.csv','focused_manifest.json']},'metrics_files':hashes})
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white'})
 def save(fig,name):fig.savefig(B/'charts'/name,dpi=150,bbox_inches='tight');plt.close(fig)
 def panel(reg,n):
  fig,axs=plt.subplots(2,4,figsize=(13.4,7.5),sharex=True,sharey=True)
  for ax,t,title in zip(axs.flat,TOPS,TN):
   for a,label,color in zip(ALGS,AN,COLORS):
    ss=groups.get((t,n,reg,'none' if reg in ['no_shock','topology_churn'] else 'random',a))
    if not ss:continue
    v=np.array([curves[ss[s]['key']]['eval'] for s in SEEDS]);mu=v.mean(0);sd=v.std(0,ddof=1)
    ax.plot(x,mu,label=label,color=color,lw=1.8);ax.fill_between(x,mu-sd,mu+sd,color=color,alpha=.09)
   ax.set_title(title);ax.grid(alpha=.18)
   if reg!='no_shock':ax.axvline(50,ls='--',c='#bb6600',lw=1)
   if reg=='transient':ax.axvline(85,ls=':',c='#bb6600',lw=1)
  axs.flat[-1].axis('off');handles,labels=axs.flat[0].get_legend_handles_labels();axs.flat[-1].legend(handles,labels,loc='center',frameon=False,fontsize=11)
  fig.supxlabel('Training episode');fig.supylabel('Held-out native return (mean +/- seed SD)');fig.tight_layout();save(fig,f'curves_{reg}_{n}.png')
 for reg in REGS:panel(reg,30)
 for n in [10,50]:panel('no_shock',n)
 # Scaling: same random selection, equal topology weight per seed.
 for reg in ['no_shock','reward_redistribution','sensor_spoofing','stealthy_action']:
  fig,ax=plt.subplots(figsize=(11,5.4))
  for a,label,color in zip(ALGS,AN,COLORS):
   mu=[];lo=[];hi=[]
   for n in [10,20,30,40,50]:
    vals=[np.mean([groups[(t,n,reg,'none' if reg=='no_shock' else 'random',a)][s]['late'] for t in TOPS]) for s in SEEDS];c=ci(vals);mu.append(c[0]);lo.append(c[0]-c[1]);hi.append(c[2]-c[0])
   ax.errorbar([10,20,30,40,50],mu,yerr=[lo,hi],label=label,color=color,marker='o',capsize=3)
  ax.set_xlabel('Agents');ax.set_ylabel('Late native return');ax.grid(alpha=.2);ax.legend(ncol=3,loc='best');save(fig,'scaling_'+reg+'.png')
 for by in ['topology','agents','regime']:
  aa=aggregate[by+'_bayesg_temporal'];fig,ax=plt.subplots(figsize=(11,5.3));v=np.array([r['ci'] for r in aa]);yy=np.arange(len(aa))
  ax.errorbar(v[:,0],yy,xerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],fmt='o',capsize=4,color=COLORS[-1]);ax.axvline(0,color='#777',ls='--');ax.set_yticks(yy,[str(r['label']).replace('_',' ')+' (c='+str(r['contexts'])+')' for r in aa]);ax.invert_yaxis();ax.set_xlabel('Adaptive minus Temporal: late native return [95% paired bootstrap CI]');ax.grid(axis='x',alpha=.2);fig.tight_layout();save(fig,'paired_'+by+'.png')
 # Four diagnostic panels, predefined ring N=30 reward-shock case.
 fig,axs=plt.subplots(2,2,figsize=(12,6.5))
 for metric,ax,title in zip(['train','eval','cost','change'],axs.flat,['Training return','Held-out native return','Retained communication weight','Adaptive change score']):
  for a,label,color in zip(ALGS,AN,COLORS):
   if metric=='change' and a!='bayesg_adaptive':continue
   ss=groups[('ring',30,'reward_redistribution','random',a)];v=np.array([curves[ss[s]['key']][metric] for s in SEEDS]);xx=x if metric=='eval' else np.arange(1,101);ax.plot(xx,v.mean(0),label=label,color=color)
  ax.axvline(50,ls='--',color='#bb6600');ax.set_title(title);ax.set_xlabel('Training episode');ax.grid(alpha=.2)
 handles,labels=axs.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=5);fig.tight_layout(rect=[0,.05,1,1]);save(fig,'diagnostics.png')
 print('Prepared',len(rows),'runs',len(stats),'configurations',len(pairs),'pairs',flush=True)

def pdf():
 from reportlab.pdfgen import canvas
 from reportlab.lib.colors import HexColor,white
 from reportlab.pdfbase import pdfmetrics
 from reportlab.pdfbase.ttfonts import TTFont
 from reportlab.lib.styles import ParagraphStyle
 from reportlab.platypus import Paragraph
 from xml.sax.saxutils import escape
 from pypdf import PdfReader,PdfWriter
 for name,file in [('Carlito','Carlito-Regular.ttf'),('Carlito-Bold','Carlito-Bold.ttf')]:pdfmetrics.registerFont(TTFont(name,'/usr/share/fonts/carlito/'+file))
 pdfmetrics.registerFontFamily('Carlito',normal='Carlito',bold='Carlito-Bold',italic='Carlito',boldItalic='Carlito-Bold')
 load=lambda n:json.loads((B/n).read_text());R=load('runs.json');G=load('groups.json');P=load('pairs.json');A=load('aggregate.json');S=load('selections.json');prov=load('provenance.json')
 W,H=806.4,626.4;navy=HexColor('#111126');blue=HexColor('#81b3ff');gold=HexColor('#ffc000');ink=HexColor('#172536');gray=HexColor('#52677d');teal=HexColor('#008f82')
 c=canvas.Canvas(str(B/'body.pdf'),pagesize=(W,H));page=0;sections=[]
 def text(t,x,y,w=730,size=12,color=ink):
  p=Paragraph(t,ParagraphStyle('p',fontName='Carlito',fontSize=size,leading=size*1.3,textColor=color));_,h=p.wrap(w,1000)
  assert y-h>38,('paragraph overflow',page,t[:40],y-h)
  p.drawOn(c,x,y-h);return y-h-12
 def new(title,subtitle='',dark=False,bookmark=False):
  nonlocal page
  if page:c.showPage()
  page+=1
  if dark:c.setFillColor(navy);c.rect(0,0,W,H,fill=1,stroke=0)
  c.setFont('Carlito-Bold',23);c.setFillColor(white if dark else ink);c.drawString(35,H-43,title)
  if subtitle:text(escape(subtitle),35,H-58,735,10,HexColor('#b8bbd5') if dark else gray)
  c.setFont('Carlito',8);c.setFillColor(HexColor('#aaaabc') if dark else gray);c.drawString(35,19,'Completed consensus sweep | 7,650 / 7,650 | 0 failures | Report: 30 November 2026');c.drawRightString(W-35,19,str(page))
  if bookmark:
   c.bookmarkPage('p'+str(page));c.addOutlineEntry(title,'p'+str(page),0);sections.append([title,page])
  return H-105
 def prose(title,paras,subtitle=''):
  y=new(title,subtitle,bookmark=True)
  for p in paras:y=text(p,35,y)
 def fig(title,name,note):
  new(title,'Five matched seeds. Native-return semantics and uncertainty are defined in Section 0.')
  c.drawImage(str(B/'charts'/name),30,108,width=W-60,height=H-205,preserveAspectRatio=True,anchor='c');text(note,35,92,735,10)
 def table(title,heads,rows,widths,note='',per=28):
  assert abs(sum(widths)-736.4)<1
  for off in range(0,len(rows),per):
   y=new(title+(' - continued' if off else ''),note,bookmark=(off==0));hh=27;rh=15
   c.setFillColor(navy);c.rect(35,y-hh,sum(widths),hh,fill=1,stroke=0);xx=35
   for h,w in zip(heads,widths):
    c.setFillColor(white);c.setFont('Carlito-Bold',8);assert pdfmetrics.stringWidth(h,'Carlito-Bold',8)<w-6,(title,h,w);c.drawString(xx+3,y-17,h);xx+=w
   y-=hh
   for i,row in enumerate(rows[off:off+per]):
    if i%2==0:c.setFillColor(HexColor('#edf2f7'));c.rect(35,y-rh,sum(widths),rh,fill=1,stroke=0)
    xx=35
    for val,w in zip(row,widths):
     val=str(val);size=8
     assert pdfmetrics.stringWidth(val,'Carlito',size)<w-6,(title,val,w)
     c.setFillColor(ink);c.setFont('Carlito',size);c.drawString(xx+3,y-10,val);xx+=w
    y-=rh
 def divider(num,title,sub):
  new('Section '+str(num)+': '+title,sub,dark=True,bookmark=True)
  text('Completed measurements across all seven topology families.<br/>Every displayed configuration has five measured seeds.',50,365,700,22,white)
 f=lambda x:f'{x:.2f}'
 ci=lambda v:f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'
 short=lambda r:'/'.join([TN[TOPS.index(r['topology'])].replace('Watts-Strogatz','WS').replace('Erdos-Renyi','ER').replace('Scale-free','SF'),str(r['agents']),RC[REGS.index(r['regime'])],{'none':'-','random':'Rnd','hubs':'Hub','boundary':'Low'}[r['selection']]])
 new('Decentralized MARL for Networked Agents',dark=True,bookmark=True)
 text('<b>under Non-Stationarity</b>',35,548,730,28,blue)
 text('Exhaustive Completed Consensus Sweep',35,488,730,21,white)
 text('7,650 successful runs | 1,530 configurations | five matched seeds',35,447,730,15,gold)
 for i,(h,t) in enumerate([('0','Protocol, evidence and metric definitions'),('1','Baseline comparison across all graph families'),('2','Non-stationarity: all seven shock regimes'),('3','Hub, low-degree and random target selection'),('4','Network-size scaling: 10 to 50 agents'),('5','Adaptive versus baseline paired comparisons'),('6','Communication and adaptation diagnostics'),('7','Conclusions, limitations and reproducibility'),('A','All configurations and exact attached run tables')]):
  text('<b>'+h+'</b>  '+t,60,391-i*30,700,13,white)
 prose('0. Completed scope and data integrity',[
  '<b>Completion verified:</b> all 7,650 distinct keys in focused_jobs.jsonl have successful rows in focused_summary.csv. Each metrics.json contains 100 training episode records and ten evaluation checkpoints. No unfinished, fabricated or imputed runs enter this report.',
  '<b>Scope:</b> consensus only; five algorithms, seven topologies, N=10/20/30/40/50, seeds 69/67/420/42/50. Each configuration has all five seeds. 1,530 configurations include one no-shock control and seven active shock regimes. Churn uses only the three communication algorithms.',
  '<b>Completed:</b> 29 November 2026, 13:44 IST (08:14 UTC). This is a new report of the completed sweep, superseding the earlier 6,884-run snapshot for this cohort.',
  '<b>Reference format:</b> dark section dividers, white figure pages, comparative tables and detailed appendices follow exhaustive_results_premidsem.pdf. Historical experiments, COGNAC pilot and discarded full-sweep cases are not pooled into these results.',
  '<b>Exact data:</b> PDF attachments contain all 7,650 run rows, all 1,530 configuration summaries, every matched algorithm-pair comparison, the frozen manifest and provenance hashes. Raw per-episode and per-agent histories remain in the original run directories.'])
 prose('0. Experimental protocol',[
  '<b>Training:</b> 100 episodes, maximum 50 steps; early termination enabled. CPU execution. Shared-policy methods use hidden size 64 and k=1; Independent PPO uses separate local policies with hidden size capped at 48. PPO: learning rate 0.001, four update epochs, gamma 0.98, GAE 0.95, clip 0.2.',
  '<b>Evaluation:</b> four greedy evaluation episodes every ten training episodes. Evaluation is held out from training trajectories but uses the same experiment seed family. Reported uncertainty concerns five training seeds, not 20 independent trials.',
  '<b>Shocks:</b> onset episode 50, fraction 0.3, strength 1.0 for reward redistribution. Transient corruption ends at 85. Random selection is the common comparison; hub and boundary targeting are additionally tested on scale-free and SBM for reward and action shocks.',
  '<b>Reward transfer:</b> delta_i = alpha (r_i - mean_selected(r)); r_received = r_native + delta. Transfers sum to zero. Unselected rewards are unchanged. Equal selected rewards produce zero transfers. Selected agents continue learning.',
  '<b>Controls:</b> selection none represents the single no-shock control for agent shocks. Churn ignores selection. IPPO and Independent PPO do not consume communication adjacency, so their redundant churn runs were excluded.'])
 prose('0. Metrics, pairing and limitations',[
  '<b>Primary score (late return):</b> arithmetic mean of held-out native return at episodes 50,60,70,80,90,100. Final return is checkpoint 100. Late area uses trapezoidal integration over 50-100. No-shock late return is simply a late-training window.',
  '<b>Different evaluated populations:</b> action/observation corruption scores operational agents outside the compromised set. Reward-only/no-shock scores the full team. Compare algorithms within the same condition; cross-regime absolute values are not full-team outcomes on an identical population.',
  '<b>Uncertainty:</b> tables report configuration mean and sample seed SD. Paired comparisons use shared seeds. 95% percentile intervals enumerate all 5^5=3,125 nonparametric bootstrap resamples. Aggregate intervals resample five per-seed context averages with equal context weight. Intervals are descriptive and not adjusted for multiple testing.',
  '<b>Recovery and cost:</b> latency is the saved training recovery-window index, not proof of sustained recovery; 0 and censored post-window values can occur. Communication cost is retained influence, not measured bytes or bandwidth. Runtime varies with concurrency, load and laptop conditions.',
  '<b>Abbreviations:</b> IP=IPPO; IN=Independent PPO; NP=Networked PPO; TB=Temporal BayesG; AB=Adaptive BayesG. ER=Erdos-Renyi; SF=scale-free; WS=Watts-Strogatz; Low=boundary/low-degree selection.'])
 divider(1,'Baseline comparison','All five algorithms, all seven graph families; no shock')
 for n in [10,30,50]:fig(f'Baseline learning curves - N={n}',f'curves_no_shock_{n}.png','Lines: five-seed means; bands: +/- one seed SD, not confidence intervals. All graph families share the same y-axis.')
 def compact(gs,title):
  table(title,['Graph/N/Regime/Sel','Algo','Late mean +/- SD','Final','Train','Weight','Latency*'],[[short(r),AC[ALGS.index(r['algorithm'])],f(r['late'][0])+' +/- '+f(r['late_sd']),f(r['final'][0]),f(r['train'][0]),f(r['cost'][0]),f(r['latency'][0])] for r in gs],[166,36,150,85,85,90,124.4],note='Five seeds per row; *latency is an implementation diagnostic, not a validated recovery duration.')
 compact([r for r in G if r['regime']=='no_shock' and r['agents']==30],'Baseline metric summary - N=30')
 divider(2,'Non-stationarity shock benchmark','Seven active regimes; common random selection where applicable; N=30')
 for reg in REGS[1:]:
  fig(RN[REGS.index(reg)]+' - all topologies',f'curves_{reg}_30.png','Dashed line: shock onset 50. Dotted line for transient: end 85. Shading: seed SD. Churn has no local-policy repetitions.')
  compact([r for r in G if r['regime']==reg and r['agents']==30 and r['selection'] in ['none','random']],RN[REGS.index(reg)]+' - metrics, N=30')
 divider(3,'Target-selection vulnerability','Scale-free and SBM; reward and action shocks; all five agent counts')
 table('Target selection minus random: all matched cases',['Graph/N/Regime','Algo','Selection','Late difference [95% paired CI]'],[[short({**v,'selection':'none'}).rsplit('/',1)[0],AC[ALGS.index(v['algorithm'])],v['selection'],ci(v['ci'])] for v in S],[190,60,130,356.4],note='Same topology family, agent count, algorithm, regime and seeds. Negative means lower late return than random targets.')
 divider(4,'Network-size scaling','Same random-selection protocols; each topology receives equal weight')
 for reg in ['no_shock','reward_redistribution','sensor_spoofing','stealthy_action']:fig('Scaling - '+RN[REGS.index(reg)],'scaling_'+reg+'.png','Five per-seed means over all seven topologies; error bars are 95% seed-bootstrap intervals. Do not pool scores across shock regimes.')
 divider(5,'Paired algorithm comparisons','Primary contrast: Adaptive BayesG minus corrected Temporal BayesG')
 for by in ['topology','agents','regime']:fig('Adaptive minus Temporal - '+by,'paired_'+by+'.png','Positive favors Adaptive. c counts matched contexts. All included contexts have five matched seeds; no partial regular-graph coverage remains.')
 aggrows=[]
 for by in ['topology','agents','regime']:
  for base in ['bayesg_temporal','networked_ppo','ippo','independent_ppo']:
   for v in A[by+'_'+base]:aggrows.append([by,str(v['label']),AC[ALGS.index(base)],v['contexts'],ci(v['ci']),str(v['positive'])+'/'+str(v['contexts'])])
 table('Adaptive versus all baselines: aggregate evidence',['Group','Stratum','Base','Contexts','Late difference [95% CI]','Positive cases'],aggrows,[65,125,36,60,300,150.4],note='Context sets differ by baseline because no local-policy churn runs exist. Positive cases count mean differences, not significant wins.')
 divider(6,'Communication and adaptation','Inspect model diagnostics without treating surprise or edge weights as causal explanations')
 fig('Training and communication - ring, N=30','diagnostics.png','Reward redistribution, random selection. Change score is a detached adaptive diagnostic; a rise is not proof of shock detection. Curves show five-seed means.')
 rew=[v for v in R if v['regime']=='reward_redistribution'];maxerr=max(v['conservation'] for v in rew)
 prose('6. What diagnostics can and cannot establish',[
  f'<b>Conservation:</b> all {len(rew):,} completed reward-shock runs have a maximum logged conservation error of {maxerr:.3e}. This is consistent with floating-point zero. {sum(v["transfers"]==0 for v in rew)} runs have zero total logged absolute transfer. Individual equal-reward steps can still have zero effect.',
  '<b>Adaptive objective:</b> PPO + value - entropy + beta KL(q||prior) + lambda(1-d) KL(q_t||stopgrad(q_previous)) + action cross-entropy + normalized reward Huber. Prior=0.85, beta=0.08, lambda=0.05; both prediction coefficients=0.5. Previous received reward enters the temporal encoder.',
  '<b>Reason for the idea:</b> reward prediction supplies a signal for incentive changes while change-weighted temporal regularization relaxes communication inertia. Direct surprise-based suppression is absent in Adaptive; surprising neighbors are not automatically harmful.',
  '<b>Interpretation:</b> this is a BayesG-inspired soft-mask PPO extension. Loss scales and change scores do not demonstrate better cooperation. Held-out task return determines whether the extra machinery helps; causal attribution needs objective ablations under this same protocol.'])
 divider(7,'Conclusions and evidence boundaries','A completed sweep resolves coverage, not all scientific uncertainty')
 v=A['agents_bayesg_temporal'];neg=sum(q['ci'][2]<0 for q in A['topology_bayesg_temporal'])
 prose('7. Measured conclusions',[
  f'<b>Adaptive remains experimental:</b> {neg}/7 graph-family aggregate intervals for Adaptive minus Temporal lie entirely below zero. Larger-team estimates are '+ '; '.join('N='+str(q['label'])+': '+ci(q['ci']) for q in v if int(q['label'])>=30)+'.',
  '<b>No universal winner is asserted:</b> shock type, selected nodes, graph and evaluation window change method comparisons. Tables expose both positive and negative contexts rather than selecting a single favorable trajectory.',
  '<b>Scope of negative result:</b> the tested adaptive coefficients and training budget do not establish a general superiority over corrected Temporal BayesG. This does not prove adaptation objectives cannot work; coefficient tuning and matched-capacity ablations remain necessary.',
  '<b>Next evidence:</b> test no-reward-prediction, fixed temporal weighting and no-temporal-regularization ablations at N=40/50; examine gradient competition; extend training and tasks. The earlier COGNAC pilot uses a different horizon and is not a substitute for these tests.'])
 prose('7. Assumptions, omissions and reproducibility',[
  '<b>Not swept here:</b> communication radius, shock fraction, shock strength and training horizon are fixed. The reference report had k-hop and fraction experiments; reproducing those sections with this dataset would invent unsupported sensitivity results. COGNAC and legacy variants are also outside this focused cohort.',
  '<b>Limits:</b> five seeds, one synthetic environment, 100 training episodes, unadjusted comparisons and differing model capacities constrain generalization. Evaluation populations differ across corruption protocols. Communication weights and recovery indices are proxies.',
  '<b>Source:</b> results/full_consensus_sweep_2026_11_28. Read focused_jobs.jsonl, focused_manifest.json, focused_summary.csv and runs/&lt;job-key&gt;/metrics.json. The provenance attachment records SHA-256 for each metrics file and configuration.',
  '<b>Revision:</b> recorded code revision and dirty-worktree flags are retained in provenance.json. A dirty flag means the revision alone cannot reconstruct all source; the local source snapshot remains available. This report does not claim a clean-commit-only reproduction.',
  '<b>Attachments:</b> use your PDF reader Attachments panel or pdfdetach -saveall. completed_runs.csv contains every run; configuration_summary.csv includes means, SDs and intervals; paired_comparisons.csv includes all same-condition algorithm pairs. Scientific charts are summaries; unrecorded step-level frames are not reconstructed.'])
 divider('A','Complete configuration ledger','All 1,530 configurations, five seeds each; exact individual records are attached as CSV')
 compact(G,'A. All configurations: returns and communication')
 table('B. All configurations: diagnostic metrics',['Graph/N/Regime/Sel','Algo','Area','Learn final','Success','Instability','Seconds*'],[[short(r),AC[ALGS.index(r['algorithm'])],f(r['area'][0]),f(r['learning'][0]),f(r['success'][0]),f(r['instability'][0]),f(r['seconds'][0])] for r in G],[166,36,105,110,85,110,124.4],note='Means over five seeds. *Runtime is observational, not a controlled hardware-speed comparison.')
 table('C. Every matched algorithm pair: primary score',['Graph/N/Regime/Sel','A-B','Late difference [95% CI]','Final difference [95% CI]'],[[short(r),AC[ALGS.index(r['a'])]+'-'+AC[ALGS.index(r['b'])],ci(r['late']),ci(r['final'])] for r in P],[166,55,255,260.4],note='A minus B; all rows have five paired seeds. Exact area, cost, latency and runtime comparisons are also attached.')
 c.save();w=PdfWriter();w.append(str(B/'body.pdf'))
 for n in ['completed_runs.csv','configuration_summary.csv','paired_comparisons.csv','provenance.json']:w.add_attachment(n,(B/n).read_bytes())
 w.add_attachment('focused_manifest.json',(SRC/'focused_manifest.json').read_bytes())
 w.add_metadata({'/Title':'Completed Consensus Sweep - Exhaustive Results','/Author':'Networked MARL research project','/Subject':'7650 measured runs; completed 29 November 2026'})
 OUT.mkdir(exist_ok=True,parents=True);dest=OUT/'Completed_Consensus_Sweep_2026_11_30.pdf'
 with dest.open('wb') as f:w.write(f)
 dump('sections.json',sections);dump('report_info.json',{'pages':len(w.pages),'bytes':dest.stat().st_size,'path':str(dest),'configurations':len(G),'runs':len(R),'pairs':len(P),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()});print('Wrote',dest,'pages',len(w.pages),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--pdf',action='store_true');a=p.parse_args()
 if a.prepare:prepare()
 if a.pdf:pdf()
 if not (a.prepare or a.pdf):p.error('Choose --prepare and/or --pdf')
