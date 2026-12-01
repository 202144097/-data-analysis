# 06. 단순 규칙(뾰족함 N배 이상이면 경고) vs 랜덤포레스트 비교 - 발표 Q&A 대비용
import os, pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
DATA = '../데이터/' if os.path.isdir('../데이터') else ''
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import *
d=pd.read_csv(DATA + 'model_data.csv',parse_dates=['week'])
F=['현재_최고점비율','최고점후_경과주','유행시작후_경과주','상승기간','변화율_1주','변화율_4주','변동성_8주','뾰족함','월']
X,y,g=d[F],d['y'].astype(int),d['dessert']
rf=lambda: RandomForestClassifier(n_estimators=300,min_samples_leaf=5,class_weight='balanced',random_state=42,n_jobs=-1)
oof=np.zeros(len(d)); oof1=np.zeros(len(d))
for tr,te in GroupKFold(5).split(X,y,g):
    m=rf().fit(X.iloc[tr],y.iloc[tr]); oof[te]=m.predict_proba(X.iloc[te])[:,1]
    m=rf().fit(X.iloc[tr][['뾰족함']],y.iloc[tr]); oof1[te]=m.predict_proba(X.iloc[te][['뾰족함']])[:,1]
sp=d['뾰족함'].values
def sc(pred,score):
    return dict(경고수=int(pred.sum()),정확도=accuracy_score(y,pred),정밀도=precision_score(y,pred,zero_division=0),재현율=recall_score(y,pred),F1=f1_score(y,pred),ROCAUC=roc_auc_score(y,score),PRAUC=average_precision_score(y,score))
R={}
for t in [2,2.5,3,4]: R[f'규칙 뾰족함>={t}배']=sc((sp>=t).astype(int),sp)
R['RF 뾰족함만']=sc((oof1>=.5).astype(int),oof1)
R['RF 9개 (thr .5)']=sc((oof>=.5).astype(int),oof)
r=pd.DataFrame(R).T.round(3); print(r.to_string())
# 같은 경고 수에서 비교
for t in [2,2.5,3]:
    k=int((sp>=t).sum()); thr=np.sort(oof)[::-1][k-1]; p=(oof>=thr).astype(int)
    print(f'규칙{t}배와 같은 경고 {k}회: RF 정밀도 {precision_score(y,p):.3f} 재현율 {recall_score(y,p):.3f} | 규칙 정밀도 {precision_score(y,(sp>=t)):.3f} 재현율 {recall_score(y,(sp>=t)):.3f}')
print('양성', y.sum(), len(y))
# 규칙이 놓친 하락 중 RF가 잡은 것
miss=(y==1)&(sp<3); print('3배 규칙이 놓친 하락',miss.sum(),'그중 RF(.5) 포착',((oof>=.5)&miss).sum())
# per-dessert bootstrap of AUC difference
rng=np.random.default_rng(0); ds=g.unique(); diffs=[]
idx={k:np.where(g==k)[0] for k in ds}
for _ in range(2000):
    s=np.concatenate([idx[k] for k in rng.choice(ds,len(ds))])
    if y.iloc[s].nunique()<2: continue
    diffs.append(roc_auc_score(y.iloc[s],oof[s])-roc_auc_score(y.iloc[s],sp[s]))
print('AUC차이 95%CI',np.percentile(diffs,[2.5,50,97.5]).round(3), 'P(diff<=0)',np.mean(np.array(diffs)<=0))
