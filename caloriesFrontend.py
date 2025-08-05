import streamlit as st
import pickle
import numpy as np 
import pandas as pd 
st.header("Calories Predictor App")
pipe=pickle.load(open("CaloriesModel.pkl","rb"))
df=pickle.load(open("caloriesDF.pkl","rb"))
Age=st.number_input("Enter the age :",min_value=1,max_value=100)
Height=st.selectbox("Enter your Height :",df['Height'].unique())
Weight=st.selectbox("Enter the weight :",df['Weight'].unique())
Duration=st.number_input("Enter the duration :")
Heart_Rate=st.selectbox("Enter the Heart_Rate :",df['Heart_Rate'].unique())
Body_Temp=st.selectbox("Enter the Body_Temp :",df['Body_Temp'].unique())
Genders=st.selectbox("Enter the Genders",options=["Male","Female"])
if st.button("Predict"):
    if Genders=="Male":
        Genders=1
    else:
        Genders=0
    inputdata=pd.DataFrame([{
        Age:Age,
        Height:Height,
        Weight:Weight,
        Duration:Duration,
        Heart_Rate:Heart_Rate,
        Body_Temp:Body_Temp,
        Genders:Genders
    }])
    
    st.title(f"The  calories you burn :{int(pipe.predict(inputdata)[0])}")
    print(inputdata)