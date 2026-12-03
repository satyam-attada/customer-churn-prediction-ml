from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, ConfusionMatrixDisplay
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'; OUT = ROOT / 'outputs'
NUM = ['tenure', 'MonthlyCharges', 'TotalCharges']
CAT = ['Contract', 'InternetService']
FEATURES = NUM + CAT

def demo_data():
    rng = np.random.default_rng(42)
    n = 2000
    tenure = rng.integers(1, 73, n)
    monthly = rng.uniform(20, 120, n).round(2)
    contract = rng.choice(['Month-to-month', 'One year', 'Two year'], n)
    internet = rng.choice(['DSL', 'Fiber optic', 'No'], n)
    logit = -0.5 - tenure/45 + (monthly-60)/65 + 1.4*(contract=='Month-to-month')
    probability = 1/(1+np.exp(-logit))
    return pd.DataFrame({'tenure':tenure,'MonthlyCharges':monthly,'TotalCharges':(tenure*monthly).round(2),'Contract':contract,'InternetService':internet,'Churn':np.where(rng.random(n)<probability,'Yes','No')})

def main():
    DATA.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
    path = DATA / 'customers.csv'
    if not path.exists():
        demo_data().to_csv(path,index=False)
        print('Generated SYNTHETIC demo data, not real customer records.')
    df = pd.read_csv(path).drop_duplicates()
    for c in NUM: df[c] = pd.to_numeric(df[c],errors='coerce')
    df = df[df.Churn.isin(['Yes','No'])].copy()
    y = df.Churn.map({'No':0,'Yes':1}); X = df[FEATURES]
    sns.countplot(data=df,x='Churn',color='steelblue'); plt.title('Churn distribution'); plt.tight_layout(); plt.savefig(OUT/'churn_distribution.png'); plt.close()
    sns.boxplot(data=df,x='Churn',y='tenure',color='steelblue'); plt.tight_layout(); plt.savefig(OUT/'tenure_by_churn.png'); plt.close()
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    X_train,X_val,y_train,y_val = train_test_split(X_train,y_train,test_size=.25,random_state=42,stratify=y_train)
    def pipeline(model):
        prep = ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),CAT)])
        return Pipeline([('prep',prep),('model',model)])
    models = {'Logistic Regression':LogisticRegression(max_iter=1000),'Random Forest':RandomForestClassifier(n_estimators=100,random_state=42)}
    rows=[]; fitted={}
    for name, model in models.items():
        p=pipeline(model); p.fit(X_train,y_train); fitted[name]=p
        rows.append({'model':name,'validation_roc_auc':roc_auc_score(y_val,p.predict_proba(X_val)[:,1])})
    comparison=pd.DataFrame(rows).sort_values('validation_roc_auc',ascending=False)
    comparison.to_csv(OUT/'validation_metrics.csv',index=False)
    name=comparison.iloc[0]['model']; best=fitted[name]
    best.fit(pd.concat([X_train,X_val]),pd.concat([y_train,y_val]))
    pred=best.predict(X_test); prob=best.predict_proba(X_test)[:,1]
    metrics={'model':name,'accuracy':accuracy_score(y_test,pred),'precision':precision_score(y_test,pred,zero_division=0),'recall':recall_score(y_test,pred,zero_division=0),'f1':f1_score(y_test,pred,zero_division=0),'roc_auc':roc_auc_score(y_test,prob)}
    pd.DataFrame([metrics]).to_csv(OUT/'test_metrics.csv',index=False)
    ConfusionMatrixDisplay.from_predictions(y_test,pred); plt.tight_layout(); plt.savefig(OUT/'confusion_matrix.png'); plt.close()
    joblib.dump(best,OUT/'model.joblib'); print(comparison.to_string(index=False)); print(metrics)
if __name__=='__main__': main()
