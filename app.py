import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sqlite3
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
st.set_page_config(page_title='EduGuard AI',page_icon='🎓',layout='wide')
ROOT=Path(__file__).parent
FIELDS=['Curricular units 1st sem (enrolled)','Curricular units 1st sem (approved)','Curricular units 1st sem (grade)','Curricular units 1st sem (evaluations)','Tuition fees up to date','Scholarship holder']
LABELS=['Enrolled units','Approved units','Average grade (0–20)','Evaluations','Fees up to date','Scholarship holder']
@st.cache_data
def load():
    p=ROOT/'students.csv'
    if not p.exists():
        d=fetch_ucirepo(id=697)
        pd.concat([d.data.features,d.data.targets],axis=1).to_csv(p,index=False)
    return pd.read_csv(p)
@st.cache_resource
def train(df):
    known=df[df.Target.isin(['Graduate','Dropout'])]
    X=known[FIELDS]; y=(known.Target=='Dropout').astype(int)
    a,b,c,d=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    tr,va,yt,yv=train_test_split(a,c,test_size=.25,random_state=42,stratify=c)
    models={'Random Forest':RandomForestClassifier(n_estimators=150,min_samples_leaf=5,random_state=42),'Logistic Regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)),'Gradient Boosting':GradientBoostingClassifier(random_state=42)}
    scores={}
    for n,m in models.items():
        m.fit(tr,yt); scores[n]=roc_auc_score(yv,m.predict_proba(va)[:,1]); m.fit(a,c)
    best=max(scores,key=scores.get); rows=[]; curves={}
    for n,m in models.items():
        p=m.predict_proba(b)[:,1]; z=m.predict(b)
        rows.append([n,accuracy_score(d,z),precision_score(d,z,zero_division=0),recall_score(d,z),f1_score(d,z),roc_auc_score(d,p)])
        curves[n]=roc_curve(d,p)[:2]
    return models[best],best,pd.DataFrame(rows,columns=['Model','Accuracy','Precision','Recall','F1','ROC-AUC']),confusion_matrix(d,models[best].predict(b)),curves,scores

def category(p): return 'High' if p>=.65 else 'Medium' if p>=.35 else 'Low'
def predict(x): return model.predict_proba(x[FIELDS])[:,1]
def history():
    with sqlite3.connect(ROOT/'history.db') as c:
        c.execute('CREATE TABLE IF NOT EXISTS predictions (student_id TEXT, risk REAL, category TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)')
        return pd.read_sql_query('SELECT * FROM predictions ORDER BY created DESC',c)
def save(rows):
    history()
    with sqlite3.connect(ROOT/'history.db') as c: c.executemany('INSERT INTO predictions(student_id,risk,category) VALUES (?,?,?)',rows)
def valid(x):
    return np.isfinite(x[FIELDS].to_numpy(dtype=float)).all() and (x[FIELDS[:4]]>=0).all().all() and (x[FIELDS[2]]<=20).all() and (x[FIELDS[1]]<=x[FIELDS[0]]).all() and x[FIELDS[4:]].isin([0,1]).all().all() and (x[[FIELDS[i] for i in [0,1,3]]]%1==0).all().all()
st.sidebar.title('EduGuard AI')
page=st.sidebar.radio('Workspace',['Overview','Risk prediction','Bulk analysis','Early warnings','Model analytics','Student history'])
st.sidebar.caption('Academic prototype • First-semester screening')
st.title('EduGuard AI')
st.caption('Student Dropout Risk Prediction and Early Warning System')
try:
    df=load(); model,best,metrics,cm,curves,scores=train(df)
except Exception as e:
    st.error(f'Dataset or training failed: {e}'); st.stop()
st.info('Research prototype: historical UCI data, not validated for your college. Scores are not calibrated probabilities or grounds for penalties. Enrolled outcomes are excluded from training.')
if page=='Overview':
    a,b,c,d=st.columns(4); a.metric('Historical records',len(df)); b.metric('Known outcomes',int(df.Target.isin(['Graduate','Dropout']).sum())); c.metric('Selected model',best); d.metric('Test accuracy',f"{metrics.loc[metrics.Model==best,'Accuracy'].iloc[0]:.1%}")
    a,b=st.columns(2); counts=df.Target.value_counts().rename_axis('Outcome').reset_index(name='Students'); a.plotly_chart(px.pie(counts,names='Outcome',values='Students',hole=.55),use_container_width=True); b.plotly_chart(px.bar(metrics,x='Model',y='ROC-AUC',color='Model'),use_container_width=True)
    st.write('Dataset: UCI Predict Students’ Dropout and Academic Success (ID 697). Only first-semester academic and fee/scholarship features are used.')
elif page=='Risk prediction':
    a,b=st.columns(2); sid=a.text_input('Student ID (optional; use a pseudonym)'); en=a.number_input(LABELS[0],0,50,6); ap=a.number_input(LABELS[1],0,int(en),min(4,int(en))); gr=b.slider(LABELS[2],0.,20.,12.); ev=b.number_input(LABELS[3],0,100,8); fee=a.checkbox(LABELS[4],True); sch=b.checkbox(LABELS[5],False)
    x=pd.DataFrame([[en,ap,gr,ev,int(fee),int(sch)]],columns=FIELDS); p=float(predict(x)[0]); cat=category(p)
    a,b=st.columns(2); a.plotly_chart(go.Figure(go.Indicator(mode='gauge+number',value=p*100,number={'suffix':'%'},title={'text':cat+' risk score'},gauge={'axis':{'range':[0,100]},'steps':[{'range':[0,35],'color':'#166534'},{'range':[35,65],'color':'#a16207'},{'range':[65,100],'color':'#991b1b'}]})),use_container_width=True)
    b.subheader('Early warning'); b.write({'High':'Offer counselling and academic support.','Medium':'Review progress and offer support.','Low':'Continue routine monitoring.'}[cat]);
    if ap<en: b.write('Review unapproved units and tutoring options.')
    if not fee: b.write('Offer financial assistance review.')
    if gr<10: b.write('Discuss academic support.')
    st.subheader('What-if analysis / local sensitivity'); st.caption('Change one input at a time; differences are model sensitivities, not causal effects.')
    scenarios=[]
    for i,val in [(1,en),(2,min(20,gr+3)),(4,1)]:
        q=x.copy(); q.iloc[0,i]=val; scenarios.append([LABELS[i],val,float(predict(q)[0])*100])
    st.dataframe(pd.DataFrame(scenarios,columns=['Changed feature','New value','Scenario risk %']),hide_index=True)
    if st.button('Save prediction',disabled=not bool(sid.strip())): save([(sid.strip(),p,cat)]); st.success('Saved locally')
    st.download_button('Download result',pd.DataFrame([{'student_id':sid,'risk':p,'category':cat}]).to_csv(index=False),'prediction.csv')
elif page=='Bulk analysis':
    template=pd.DataFrame([['ST001',6,4,12,8,1,0]],columns=['student_id']+FIELDS); st.download_button('Download CSV template',template.to_csv(index=False),'template.csv'); f=st.file_uploader('Upload CSV',type='csv')
    if f:
        try:
            x=pd.read_csv(f); x[FIELDS]=x[FIELDS].apply(pd.to_numeric); assert 'student_id' in x and valid(x), 'Invalid or missing input values'; x['risk']=predict(x); x['category']=x.risk.map(category); st.dataframe(x); st.download_button('Download predictions',x.to_csv(index=False),'predictions.csv');
            if st.button('Save batch locally'): save(list(x[['student_id','risk','category']].itertuples(index=False,name=None))); st.success('Saved')
        except Exception as e: st.error(str(e))
elif page=='Model analytics':
    st.write('Model selected by validation ROC-AUC; comparison below uses a separate held-out test set.'); st.write('Validation ROC-AUC',scores); st.dataframe(metrics.style.format({k:'{:.3f}' for k in metrics.columns[1:]})); st.plotly_chart(px.imshow(cm,text_auto=True,x=['Graduate','Dropout'],y=['Graduate','Dropout'],labels={'x':'Predicted','y':'Actual'})); fig=go.Figure()
    for n,(fpr,tpr) in curves.items(): fig.add_scatter(x=fpr,y=tpr,name=n)
    fig.update_layout(xaxis_title='False positive rate',yaxis_title='True positive rate',title='ROC curves'); st.plotly_chart(fig)
else:
    h=history(); st.subheader(page)
    if page=='Early warnings': h=h[h.category=='High']
    q=st.text_input('Search student ID'); h=h[h.student_id.str.contains(q,case=False,regex=False,na=False)]; st.dataframe(h); st.download_button('Export records',h.to_csv(index=False),'records.csv')
