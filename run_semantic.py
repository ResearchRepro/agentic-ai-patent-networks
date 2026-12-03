import argparse,zipfile,io,json,itertools
from collections import Counter
from pathlib import Path
import numpy as np,pandas as pd,networkx as nx
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics import normalized_mutual_info_score,adjusted_rand_score,adjusted_mutual_info_score,silhouette_score
ap=argparse.ArgumentParser();ap.add_argument('--archive',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);a=ap.parse_args();a.out.mkdir(exist_ok=True,parents=True)
with zipfile.ZipFile(a.archive) as z:
 def read(p):return pd.read_csv(io.BytesIO(z.read('12_completed_validation/'+p)),keep_default_na=False)
 m=read('inputs/retained_7604_manifest.csv');p=read('inputs/lexical_profiles.csv');kw=read('repo_inputs/per_doc_keywords.csv');km=read('repo_inputs/keyword_memberships.csv');emb=np.load(io.BytesIO(z.read('12_completed_validation/author_baseline_outputs/sentence_embeddings.npy')))
terms=km.key.tolist();termset=set(terms);ix={x:i for i,x in enumerate(terms)};groups=[sorted(set(g.keyword)&termset) for _,g in kw.groupby('row_index',sort=False)];c=Counter(e for x in groups for e in itertools.combinations(x,2));G=nx.Graph();G.add_nodes_from(terms);G.add_weighted_edges_from((u,v,w) for (u,v),w in c.items());assert len(G)==5957 and G.number_of_edges()==194172
base=km.community.to_numpy();parts=[];rows=[];jrows=[];co=np.zeros((len(terms),len(terms)),dtype=np.uint8)
for gamma in [.5,.75,1,1.25,1.5]:
 for seed in range(3):
  cs=nx.community.louvain_communities(G,resolution=gamma,seed=seed,weight='weight');y=np.zeros(len(terms),int)
  for k,s in enumerate(cs):
   idx=np.array([ix[t] for t in s]);y[idx]=k;co[np.ix_(idx,idx)]+=1
  parts.append(y);rows.append(dict(gamma=gamma,seed=seed,communities=len(cs),Q=nx.community.modularity(G,cs,resolution=gamma,weight='weight'),NMI_vs_released=normalized_mutual_info_score(base,y)))
  for cid in sorted(set(base)):
   idx=base==cid;best=max((sum(idx&(y==k))/sum(idx|(y==k)) for k in set(y)));jrows.append(dict(gamma=gamma,seed=seed,released_group=int(cid),best_jaccard=best))
  print('stability',gamma,seed,rows[-1],flush=True)
pd.DataFrame(rows).to_csv(a.out/'semantic_multiseed.csv',index=False);pd.DataFrame(jrows).to_csv(a.out/'semantic_jaccard.csv',index=False);np.savez_compressed(a.out/'semantic_consensus_counts.npz',counts=co,terms=np.array(terms),denominator=len(parts));pd.DataFrame(np.array(parts).T,columns=[f'g{r["gamma"]}_s{r["seed"]}' for r in rows]).assign(term=terms).to_csv(a.out/'semantic_partitions.csv',index=False)
# LDA on the same titles/abstracts, one fixed seed; lexical unique-winner comparison.
text=(m.title+' '+m.abstract).tolist();vec=CountVectorizer(lowercase=True,stop_words='english',min_df=5,max_df=.9,max_features=6000,token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z]+\b');X=vec.fit_transform(text);lda=LatentDirichletAllocation(n_components=7,learning_method='online',max_iter=12,batch_size=256,random_state=0,n_jobs=1);theta=lda.fit_transform(X);labels=theta.argmax(1);names=vec.get_feature_names_out();pd.DataFrame([{'topic':i,'top_words':' '.join(names[np.argsort(w)[-12:][::-1]])} for i,w in enumerate(lda.components_)]).to_csv(a.out/'lda_topics.csv',index=False);pd.DataFrame(theta,columns=[f'topic_{i}' for i in range(7)]).assign(family_id=m.family_id).to_csv(a.out/'lda_family_profiles.csv',index=False)
p=m[['family_id','row_index']].merge(p,on=['family_id','row_index'],validate='one_to_one');T=p[[c for c in p if c.startswith('community_')]].to_numpy(float);eligible=(T.sum(1)>0)&((T==T.max(1,keepdims=True)).sum(1)==1);print('embedshape',emb.shape,'elig',eligible.sum(),flush=True)
idx=np.flatnonzero(eligible);y=T.argmax(1);res=dict(n=int(eligible.sum()),n_topics=7,seed=0,features=X.shape[1],NMI=normalized_mutual_info_score(y[idx],labels[idx]),ARI=adjusted_rand_score(y[idx],labels[idx]),AMI=adjusted_mutual_info_score(y[idx],labels[idx]),perplexity_training=float(lda.perplexity(X)))
# same held-out feature space (archived sentence embeddings), same fixed sample for each representation.
if len(emb)==len(m):
 sub=np.random.default_rng(20261203).choice(idx,size=min(2000,len(idx)),replace=False);res['sample_n']=len(sub);res['lexical_silhouette_embedding_cosine']=silhouette_score(emb[sub],y[sub],metric='cosine');res['lda_silhouette_embedding_cosine']=silhouette_score(emb[sub],labels[sub],metric='cosine')
(a.out/'lda_metrics.json').write_text(json.dumps(res,indent=2));print('LDA',res,flush=True)
