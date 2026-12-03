import argparse,zipfile,io,itertools,json
from collections import Counter
from pathlib import Path
import numpy as np,pandas as pd,networkx as nx
from scipy.optimize import linear_sum_assignment
from scipy import sparse
ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--B',type=int,default=10);a=ap.parse_args();o=a.out
with zipfile.ZipFile(a.archive) as z:
 def read(p):return pd.read_csv(io.BytesIO(z.read('12_completed_validation/'+p)),keep_default_na=False)
 m=read('inputs/retained_7604_manifest.csv');k=read('repo_inputs/per_doc_keywords.csv');mem=read('repo_inputs/keyword_memberships.csv');p=read('inputs/lexical_profiles.csv')
terms=mem.key.tolist();ti={t:i for i,t in enumerate(terms)};groups={i:sorted(set(ti[t] for t in g.keyword if t in ti)) for i,g in k.groupby('row_index')};N=len(m);cols=sorted(mem.community.unique());base=np.array([cols.index(c) for c in mem.community]);T=p[[f'community_{c}' for c in cols]].to_numpy(float);valid=(T.sum(1)>0)&((T==T.max(1,keepdims=True)).sum(1)==1);winner=T.argmax(1);rng=np.random.default_rng(20261203);rows=[];stable=np.zeros(N,int)
for b in range(a.B):
 weights=rng.multinomial(N,np.full(N,1/N));counts=Counter()
 for i,ts in groups.items():
  if weights[i]:
   for e in itertools.combinations(ts,2):counts[e]+=int(weights[i])
 G=nx.Graph();G.add_weighted_edges_from((u,v,w) for (u,v),w in counts.items());c=nx.community.louvain_communities(G,seed=b,weight='weight');y=np.full(len(terms),-1,int)
 for j,cs in enumerate(c):y[list(cs)]=j
 mat=np.zeros((len(cols),len(c)))
 for i in range(len(cols)):
  for j in range(len(c)):
   x=base==i;z=y==j;mat[i,j]=sum(x&z)/sum(x|z)
 rr,cc=linear_sum_assignment(-mat);match={j:i for i,j in zip(rr,cc)};ys=np.array([match.get(j,-1) for j in y]);same=0;assigned=0
 for i,ts in groups.items():
  if not valid[i]:continue
  # unmatched terms remain explicit competing group; absent graph terms receive unmatched group.
  ct=Counter(ys[ts]);maxv=max(ct.values());win=[j for j,v in ct.items() if v==maxv]
  if len(win)==1 and win[0]>=0:
   assigned+=1
   if win[0]==winner[i]:same+=1;stable[i]+=1
 rows.append(dict(replicate=b,seed=b,n_nodes=len(G),communities=len(c),unique_winner_families=int(valid.sum()),matched_unique_winners=assigned,same_family_label=same,proportion_same=same/valid.sum()));print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(o/'semantic_family_bootstrap.csv',index=False);pd.DataFrame({'family_id':m.family_id[valid],'same_count':stable[valid],'replicates':a.B}).to_csv(o/'semantic_family_stability.csv',index=False)
