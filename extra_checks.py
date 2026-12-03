import argparse,zipfile,io,json
from pathlib import Path
import pandas as pd,numpy as np,networkx as nx
from sklearn.metrics import normalized_mutual_info_score
ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();o=a.out
with zipfile.ZipFile(a.archive) as z:
 def read(p):return pd.read_csv(io.BytesIO(z.read('12_completed_validation/'+p)),keep_default_na=False)
 m=read('inputs/retained_7604_manifest.csv');p=read('inputs/lexical_profiles.csv');man=read('inputs/author_baseline_manifest.csv');assert m.family_id.equals(man.family_id) and m.row_index.equals(man.row_index)
map=dict(pd.read_csv(o/'applicant_mapping.csv').values);A=[sorted({map[x.strip()] for x in s.split(';;') if x.strip()}) for s in m.applicants];ks=np.array([len(x) for x in A]);L=len(set.union(*[set(x) for x in A]));T=p[[x for x in p if x.startswith('community_')]].to_numpy(float);cols=[x for x in p if x.startswith('community_')]
# Expected HHI in each profile, fixed family weights and equal-probability applicant null.
x=pd.read_csv(o/'hhi_corrected.csv');x['expected_uniform_null']=[10000*(1/L+(1-1/L)*np.sum(t*t/ks)/t.sum()**2) for t in [np.ones(len(A))]+list(T.T)];x.to_csv(o/'hhi_corrected_with_expected.csv',index=False)
G=nx.from_pandas_edgelist(pd.read_csv(o/'corrected_org_edges.csv'),'source','target','weight');cc=sorted(nx.connected_components(G),key=lambda c:(-len(c),min(c)));g=G.subgraph(cc[0]);out=[]
for scope,graph in [('whole',G),('largest',g)]:
 for method,com in [('connected_components',list(nx.connected_components(graph))),('greedy_modularity',nx.community.greedy_modularity_communities(graph,weight='weight')),('louvain_seed_2',nx.community.louvain_communities(graph,seed=2,weight='weight'))]:out.append(dict(scope=scope,method=method,groups=len(com),modularity=nx.community.modularity(graph,com,weight='weight')))
pd.DataFrame(out).to_csv(o/'graph_baselines.csv',index=False)
# Unique-winner ablation: same subset for hard and fractional term allocations; organizational component assignment unchanged.
comp={a:i+1 for i,c in enumerate(cc) for a in c};O=np.zeros((len(A),10));
for i,aa in enumerate(A):
 c=comp.get(aa[0]);j=c-1 if c is not None and c<=8 else (8 if c else 9);O[i,j]=1
eligible=(T.sum(1)>0)&((T==T.max(1,keepdims=True)).sum(1)==1);hard=np.eye(T.shape[1])[T.argmax(1)];
def v(M):
 e=np.outer(M.sum(1),M.sum(0))/M.sum();return np.sqrt(np.divide((M-e)**2,e,out=np.zeros_like(e),where=e>0).sum()/(M.sum()*min(sum(M.sum(1)>0)-1,sum(M.sum(0)>0)-1)))
rows=[]
for method,Z in [('fractional',T),('hard_unique_winner',hard)]:
 M=Z[eligible].T@O[eligible];rows.append(dict(method=method,families=int(eligible.sum()),cramers_v=v(M)));pd.DataFrame(M,index=cols).to_csv(o/f'crosswalk_ablation_{method}.csv')
pd.DataFrame(rows).to_csv(o/'crosswalk_assignment_sensitivity.csv',index=False)
print(x[['scope','hhi','expected_uniform_null']].to_string(index=False));print(pd.DataFrame(rows));print(pd.DataFrame(out))
