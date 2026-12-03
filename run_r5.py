import argparse,zipfile,io,json,re,hashlib,math
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np,pandas as pd,networkx as nx
ap=argparse.ArgumentParser();ap.add_argument('--archive',required=True,type=Path);ap.add_argument('--audit',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--B',type=int,default=10000);args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
seed=20261203;rng=np.random.default_rng(seed)
with zipfile.ZipFile(args.archive) as z:
 def read(p):return pd.read_csv(io.BytesIO(z.read('12_completed_validation/'+p)),keep_default_na=False)
 m=read('inputs/retained_7604_manifest.csv');p=read('inputs/lexical_profiles.csv');pairs=read('inputs/entity_pairs_final_reference.csv')
assert m.family_id.is_unique and p.family_id.is_unique and len(m)==7604
p=m[['family_id','row_index']].merge(p,on=['family_id','row_index'],validate='one_to_one');cols=[c for c in p if c.startswith('community_')];T0=p[cols].to_numpy(float);valid=T0.sum(1)>0;T=T0[valid];assert np.allclose(T.sum(1),1)
apps0=[set(x.strip() for x in s.split(';;') if x.strip()) for s in m.applicants];labels0=set.union(*apps0)
corrections={'IMTEL CORP':'INTEL CORP','INTEL CORPORARTION':'INTEL CORP','INTEL CORPORATION':'INTEL CORP'}
assert (set(corrections)|{'INTEL CORP'}) <= labels0
def scenario(threshold=None, original=False):
 parent={a:a for a in labels0}
 def find(a):
  while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
  return a
 def union(a,b):
  a,b=find(a),find(b)
  if a!=b:parent[max(a,b)]=min(a,b)
 if not original:
  for a,b in corrections.items():parent[a]=b
 if threshold is not None:
  for r in pairs.itertuples():
   if r.final_label=='Same entity' and r.normalized_levenshtein_similarity>=threshold:union(r.name_a,r.name_b)
 mapping={a:find(a) for a in sorted(labels0)};A=[sorted({mapping[a] for a in x}) for x in apps0];weights=Counter(e for x in A for e in combinations(x,2));G=nx.Graph();G.add_weighted_edges_from((a,b,w) for (a,b),w in sorted(weights.items()));cc=sorted(nx.connected_components(G),key=lambda c:(-len(c),min(c)));L=G.subgraph(cc[0]);Qc=nx.community.modularity(G,cc,weight='weight');fits=[(nx.community.modularity(G,c,weight='weight'),s,len(c)) for s in range(5) for c in [nx.community.louvain_communities(G,seed=s,weight='weight')]];Q,s,k=max(fits,key=lambda x:(x[0],-x[1]));lc=nx.community.louvain_communities(L,seed=0,weight='weight');credit=Counter();[credit.update({a:1/len(x) for a in x}) for x in A];n=len(A)
 row=dict(scenario='original' if original else ('corrected' if threshold is None else f'corrected_plus_reviewed_{threshold}'),applicants=len(credit),single=sum(len(x)==1 for x in A),multi=sum(len(x)>1 for x in A),nodes=len(G),edges=G.number_of_edges(),components=len(cc),largest=len(cc[0]),largest_edges=L.number_of_edges(),largest_pct=100*len(L)/len(G),mean_degree=2*G.number_of_edges()/len(G),mean_weighted_degree=2*G.size(weight='weight')/len(G),density=nx.density(G),clustering=nx.average_clustering(G),diameter_largest=nx.diameter(L),mean_path_largest=nx.average_shortest_path_length(L),repeated_edges=sum(w>1 for w in weights.values()),total_edge_weight=sum(weights.values()),component_modularity=Qc,louvain_modularity=Q,louvain_communities=k,louvain_seed=s,largest_modularity=nx.community.modularity(L,lc,weight='weight'),largest_louvain_groups=len(lc),hhi=10000*sum((v/n)**2 for v in credit.values()))
 return row,A,G,cc,mapping,credit
orig,*_=scenario(original=True);main,A,G,cc,mapping,credit=scenario();sens=[orig,main]+[scenario(t)[0] for t in [.85,.9,.95,0]];pd.DataFrame(sens).to_csv(out/'organization_sensitivity.csv',index=False);print('ORG',main,flush=True);assert orig['nodes']==864 and orig['edges']==1347
pd.DataFrame(mapping.items(),columns=['original','corrected']).to_csv(out/'applicant_mapping.csv',index=False);pd.DataFrame([(a,b,d['weight']) for a,b,d in G.edges(data=True)],columns=['source','target','weight']).to_csv(out/'corrected_org_edges.csv',index=False)
comp={a:i+1 for i,c in enumerate(cc) for a in c};pd.DataFrame([(a,comp[a],G.degree(a),G.degree(a,weight='weight')) for a in sorted(G)],columns=['applicant','component','degree','weighted_degree']).to_csv(out/'component_memberships.csv',index=False)
compcount=Counter(comp[x[0]] for x in A if x[0] in comp);pd.DataFrame([dict(component=i+1,nodes=len(c),edges=G.subgraph(c).number_of_edges(),total_weight=G.subgraph(c).size(weight='weight'),family_count=compcount[i+1],members=' | '.join(sorted(c))) for i,c in enumerate(cc)]).to_csv(out/'components.csv',index=False);pd.DataFrame(Counter(dict(G.degree()).values()).items(),columns=['degree','nodes']).sort_values('degree').to_csv(out/'degree_distribution.csv',index=False)
gnames=[f'CC{i:02}' for i in range(1,9)]+['OTHER_CONNECTED','NO_COAPPLICATION_NODE'];O0=np.zeros((len(A),10));portfolio=Counter(a for x in A for a in x)
for i,x in enumerate(A):
 for a in x:
  c=comp.get(a);j=c-1 if c is not None and c<=8 else (8 if c is not None else 9);O0[i,j]+=1/len(x)
O=O0[valid];n=len(O);M=T.T@O;assert abs(M.sum()-n)<1e-6
size=np.array([max(portfolio[a] for a in x) for x in A])[valid];multi=np.array([len(x)>1 for x in A])[valid];strata=2*np.digitize(size,[2,6,21,101])+multi;designs={'global':[np.arange(n)],'portfolio':[np.flatnonzero(strata==s) for s in sorted(set(strata))]};pd.DataFrame({'family_id':m.family_id[valid],'stratum':strata,'max_applicant_portfolio':size,'multiple_applicants':multi}).to_csv(out/'portfolio_strata.csv',index=False)
def expected(groups):return sum(np.outer(T[ix].sum(0),O[ix].sum(0))/len(ix) for ix in groups)
def stat(a,e):return float(np.sum(np.divide((a-e)**2,e,out=np.zeros_like(e),where=e>1e-12)))
def v(a):
 tot=a.sum();e=np.outer(a.sum(1),a.sum(0))/tot;return math.sqrt(stat(a,e)/(tot*min(sum(a.sum(1)>0)-1,sum(a.sum(0)>0)-1)))
def bh(x):
 order=np.argsort(x);q=np.empty_like(x);q[order]=np.minimum(1,np.minimum.accumulate((x[order]*len(x)/np.arange(1,len(x)+1))[::-1])[::-1]);return q
summary={};cells=[];nulls={}
for name,groups in designs.items():
 e=expected(groups);s=stat(M,e);ex=np.zeros(M.shape,int);dist=np.zeros(args.B);perm=np.arange(n)
 for b in range(args.B):
  for ix in groups:perm[ix]=rng.permutation(ix)
  z=T[perm].T@O;dist[b]=stat(z,e);ex+=np.abs(z-e)>=np.abs(M-e)-1e-10
 pv=(1+ex)/(args.B+1);q=bh(pv.ravel()).reshape(pv.shape);nulls[name]=dist;summary[name]=dict(statistic=s,null_mean=float(dist.mean()),null_sd=float(dist.std(ddof=1)),null_q025=float(np.quantile(dist,.025)),null_q975=float(np.quantile(dist,.975)),p=float((1+sum(dist>=s-1e-10))/(args.B+1)),BH_cells=int((q<.05).sum()),stratum_counts=[len(ix) for ix in groups]);print(name,summary[name],flush=True)
 for i,c in enumerate(cols):
  for j,g in enumerate(gnames):cells.append(dict(null=name,term_group=c,org_group=g,observed=M[i,j],expected=e[i,j],row_pct=100*M[i,j]/M[i,:].sum(),col_pct=100*M[i,j]/M[:,j].sum(),p=pv[i,j],q=q[i,j]))
pd.DataFrame(cells).to_csv(out/'crosswalk_cells.csv',index=False);pd.DataFrame(M,index=cols,columns=gnames).to_csv(out/'crosswalk_matrix.csv');pd.DataFrame(nulls).to_csv(out/'crosswalk_nulls.csv',index=False)
blocks=defaultdict(list)
for i,x in enumerate([a for a,ok in zip(A,valid) if ok]):
 b=('CC',comp[x[0]]) if x[0] in comp else ('SINGLE',x[0]);assert all(comp.get(a)==comp.get(x[0]) for a in x);blocks[b].append(i)
BM=np.stack([T[ix].T@O[ix] for ix in blocks.values()]);Bflat=BM.reshape(len(BM),-1);boot=[]
for _ in range(2000):
 w=rng.multinomial(len(BM),np.full(len(BM),1/len(BM)));boot.append(v((w@Bflat).reshape(M.shape)))
summary['effect']=dict(cramers_v=v(M),block_bootstrap_percentile_95=np.quantile(boot,[.025,.975]).tolist(),blocks=len(BM),replicates=2000);pd.DataFrame({'cramers_v':boot}).to_csv(out/'crosswalk_block_bootstrap.csv',index=False);print('EFFECT',summary['effect'],flush=True)
L=len(credit);N=len(A);ks=np.array([len(x) for x in A]);hhi_expected=10000*(1/L+(1-1/L)*np.sum(1/ks)/N**2);hhi=[]
for b in range(args.B):
 kmax=ks.max();draw=rng.integers(L,size=(N,kmax));
 for j in range(1,kmax):
  ii=np.flatnonzero((ks>j)&np.any(draw[:,:j]==draw[:,j,None],axis=1));
  while len(ii):
   draw[ii,j]=rng.integers(L,size=len(ii));ii=ii[np.any(draw[ii,:j]==draw[ii,j,None],axis=1)]
 mask=np.arange(kmax)[None,:]<ks[:,None];cnt=np.bincount(draw[mask],weights=np.broadcast_to(1/ks[:,None],draw.shape)[mask],minlength=L);hhi.append(10000*np.sum((cnt/N)**2))
hhi=np.array(hhi);summary['hhi']=dict(observed=main['hhi'],equal_probability_null_expected=float(hhi_expected),null_mean=float(hhi.mean()),null_q025=float(np.quantile(hhi,.025)),null_q975=float(np.quantile(hhi,.975)),p_upper=float((1+sum(hhi>=main['hhi']))/(args.B+1)),applicant_pool=L);pd.DataFrame({'hhi':hhi}).to_csv(out/'hhi_equal_probability_null.csv',index=False);print('HHI',summary['hhi'],flush=True)
rows=[]
for c,t in [('ALL',np.ones(N))]+[(c,T0[:,i]) for i,c in enumerate(cols)]:
 co=Counter()
 for x,w in zip(A,t):
  if w>0:co.update({a:w/len(x) for a in x})
 total=sum(co.values());top=max(co,key=co.get);rows.append(dict(scope=c,family_credit=total,hhi=10000*sum((x/total)**2 for x in co.values()),top_label=top,top_pct=100*co[top]/total,labels=len(co),positive_families=int(sum(t>0))))
pd.DataFrame(rows).to_csv(out/'hhi_corrected.csv',index=False)
a=pd.read_csv(args.audit,keep_default_na=False);j=a.merge(m[['publication_number','title','family_id','row_index','applicants']],left_on='Publication_Number',right_on='publication_number',how='left',validate='many_to_one');normtitle=lambda t:re.sub(r'[^a-z0-9]','',t.lower());j['title_exact']=[normtitle(x)==normtitle(y) for x,y in zip(j.Title,j.title)];j['duplicate_id']=j.Publication_Number.duplicated(False);j['included']=j.publication_number.notna()&(~j.duplicate_id|j.title_exact);assert not j[j.included].Publication_Number.duplicated().any();j.to_csv(out/'audit_join_review.csv',index=False);a=j[j.included];aidx=a.row_index.to_numpy(int);audit=[]
for rule in ['Strict','Broad']:
 labels=a['Verdict_'+rule].to_numpy()
 for c,t in [('ALL',np.ones(len(a)))]+[(c,T0[aidx,i]) for i,c in enumerate(cols)]:
  total=t.sum();audit.append(dict(rule=rule,term_group=c,family_credit=total,TP=float(t[labels=='TP'].sum()),AMB=float(t[labels=='AMB'].sum()),FP=float(t[labels=='FP'].sum()),TP_pct=100*t[labels=='TP'].sum()/total if total else np.nan))
pd.DataFrame(audit).to_csv(out/'audit_fractional_by_group.csv',index=False);summary['audit']=dict(csv_rows=len(j),unique_ids=j.Publication_Number.nunique(),duplicate_rows=int(j.duplicate_id.sum()),excluded_mismatching_duplicates=int((~j.included).sum()),included=len(a),strict=a.Verdict_Strict.value_counts().to_dict(),broad=a.Verdict_Broad.value_counts().to_dict(),profiles=int((T0[aidx].sum(1)>0).sum()));print('AUDIT',summary['audit'],flush=True)
summary['parameters']=dict(seed=seed,permutations=args.B,archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),audit_sha256=hashlib.sha256(args.audit.read_bytes()).hexdigest(),numpy=np.__version__,networkx=nx.__version__,cohort=len(m),included=n,semantic_columns=cols,corrected_explicit_aliases=corrections,bootstrap='2,000 applicant-disjoint block resamples; descriptive conditional sensitivity, not a population CI',portfolio_null='permute complete term profiles within bins of maximum applicant family count (1, 2–5, 6–20, 21–100, >=101) crossed with single vs multiple applicant; does not preserve exact within-applicant technology mix');(out/'summary.json').write_text(json.dumps(summary,indent=2))
