import streamlit as st
import pandas as pd
from sklearn.datasets import fetch_california_housing
import pickle
from sklearn.preprocessing import MinMaxScaler
import time
import numpy as np

st.title("Housing Price Prediction Using Machine Learning")

st.image('https://imgs.search.brave.com/StY2blmBtZRt_6IMIeQ6OQMTg9JJ2k6fvByjhg39rAY/rs:fit:500:0:1:0/g:ce/aHR0cHM6Ly93d3cu/bm9yYWRhcmVhbGVz/dGF0ZS5jb20vd3At/Y29udGVudC91cGxv/YWRzLzIwMjQvMDQv/SG91c2luZy1NYXJr/ZXQtQ3Jhc2gtRm9y/ZWNhc3QuanBn')

st.write('''We are a team of data enthusiasts passionate about harnessing the power of Machine Learning to solve real-world problems. Our project, Housing Price Prediction, is designed to provide accurate and data-driven insights into property values.''')

data = fetch_california_housing()
df=pd.DataFrame(data.data,columns=data.feature_names)
df['MedHouseVal']=data.target

X = df.iloc[:,:-2]

scaler=MinMaxScaler()
scaled_X=scaler.fit_transform(X)



st.sidebar.title('Select House Features🏠')
st.sidebar.image('https://imgs.search.brave.com/U7YjAU86MaQgzC28lIKzYEM5O0Arr7lZbCcEyfsA9tE/rs:fit:860:0:0:0/g:ce/aHR0cHM6Ly9tZWRp/YS50ZW5vci5jb20v/bWpuclo4Wl82OUFB/QUFBbS9mb3Itc2Fs/ZS1kcmVhbS1ob21l/LndlYnA')
all_value=[]
for i in X.columns:
    value=st.sidebar.slider(f'Select {i} value')
    all_value.append(value)

final_data = [all_value]

final_data=scaler.transform(final_data)
with open('chatgpt_for_house.pkl','rb') as f:
    chatgpt=pickle.load(f)
print('Model Loaded Successfully!!!')

price=chatgpt.predict(final_data)[0]

if price:
    with st.spinner('Wait for price predictio...'):
        time.sleep(5)
    st.success(f'Predicted price is: ${np.abs(round(price*100000,2))}')


