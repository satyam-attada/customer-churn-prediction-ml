from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
st.title('Customer Churn Prediction')
st.caption('Educational demonstration; not a production decision system.')
path=Path(__file__).resolve().parent/'outputs'/'model.joblib'
if not path.exists():
    st.error('Run python train.py first.'); st.stop()
model=joblib.load(path)
tenure=st.slider('Tenure (months)',1,72,12)
monthly=st.number_input('Monthly charges',20.0,120.0,60.0)
contract=st.selectbox('Contract',['Month-to-month','One year','Two year'])
internet=st.selectbox('Internet service',['DSL','Fiber optic','No'])
if st.button('Predict churn'):
    row=pd.DataFrame([{'tenure':tenure,'MonthlyCharges':monthly,'TotalCharges':tenure*monthly,'Contract':contract,'InternetService':internet}])
    p=model.predict_proba(row)[0,1]
    st.metric('Estimated churn probability',f'{p:.1%}')
    st.write('Predicted churn' if p>=.5 else 'Predicted retention')
