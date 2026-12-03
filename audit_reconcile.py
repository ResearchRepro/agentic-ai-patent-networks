import argparse,zipfile,io,json,re,math
from pathlib import Path
import pandas as pd,numpy as np
ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path,required=True);ap.add_argument('--audit',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();o=a.out;o.mkdir(exist_ok=True,parents=True)
with zipfile.ZipFile(a.archive) as z:
 def read(p):return pd.read_csv(io.BytesIO(z.read('12_completed_validation/'+p)),keep_default_na=False)
 m=read('inputs/retained_7604_manifest.csv');p=read('inputs/lexical_profiles.csv')
normal=lambda s:re.sub('[^a-z0-9]','',str(s).lower());m['normalized_title']=m.title.map(normal);m['normalized_applicants']=m.applicants.map(normal);d=pd.read_csv(a.audit,keep_default_na=False);d['corrected_publication_number']=d.Publication_Number;d['id_status']='source_id_unique';dup=d.Publication_Number.duplicated(False)
for i,r in d[dup].iterrows():
 matches=m[(m.normalized_title==normal(r.Title))&(m.normalized_applicants==normal(r.Applicant))];assert len(matches)==1;d.loc[i,'corrected_publication_number']=matches.iloc[0].publication_number;d.loc[i,'id_status']='exact_title_and_applicant_match'
assert d.corrected_publication_number.is_unique
j=d.merge(m[['publication_number','title','family_id','row_index','applicants']],left_on='corrected_publication_number',right_on='publication_number',how='left',validate='one_to_one');assert j.family_id.notna().all();j.to_csv(o/'audit_reconciled_199.csv',index=False);p=j[['family_id','row_index']].merge(p,on=['family_id','row_index'],validate='one_to_one');cols=[x for x in p if x.startswith('community_')];T=p[cols].to_numpy(float);result=[]
for rule in ['Strict','Broad']:
 labels=j['Verdict_'+rule].to_numpy()
 for c,t in [('ALL',np.ones(len(j)))]+[(c,T[:,i]) for i,c in enumerate(cols)]:
  tot=t.sum();result.append(dict(rule=rule,term_group=c,family_credit=tot,TP=float(t[labels=='TP'].sum()),AMB=float(t[labels=='AMB'].sum()),FP=float(t[labels=='FP'].sum()),TP_pct=100*t[labels=='TP'].sum()/tot if tot else np.nan))
pd.DataFrame(result).to_csv(o/'audit_reconciled_by_group.csv',index=False)
def wilson(k,n):
 z=1.959963984540054;p=k/n;den=1+z*z/n;c=(p+z*z/(2*n))/den;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;return [c-h,c+h]
s={'rows':len(j),'strict':j.Verdict_Strict.value_counts().to_dict(),'broad':j.Verdict_Broad.value_counts().to_dict(),'strict_wilson_95':wilson(sum(j.Verdict_Strict=='TP'),len(j)),'broad_wilson_95':wilson(sum(j.Verdict_Broad=='TP'),len(j)),'all_strict_positive_also_broad':bool((j.loc[j.Verdict_Strict=='TP','Verdict_Broad']=='TP').all()),'resolved_id_changes':int(sum(j.Publication_Number!=j.corrected_publication_number)),'note':'Initial target sample 200; author confirmed one duplicate, leaving 199 distinct records. Repeated publication identifiers reconciled by exact normalized title and applicant; no new manual judgments.'};(o/'audit_reconciled_summary.json').write_text(json.dumps(s,indent=2));print(s)
