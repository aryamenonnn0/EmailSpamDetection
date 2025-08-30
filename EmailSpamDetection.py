import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB 
import streamlit as st
data=pd.read_csv("C:\\Users\\aryam\\Desktop\\arya\\ML\\spam.csv")
data.drop_duplicates(inplace=True)
data['Category']=data['Category'].replace(['ham','spam'],['Not Spam','Spam'])
mess=data['Message']
cat=data['Category']
(mess_train,mess_test,cat_train,cat_test)=train_test_split(mess,cat,test_size=0.2)
cv=CountVectorizer(stop_words='english')
features=cv.fit_transform(mess_train)

#creating a model
model=MultinomialNB()
#training our data
model.fit(features,cat_train)
#testing
features_test=cv.transform(mess_test)
#predict data
def predict(message):
    input_message=cv.transform([message])
    result=model.predict(input_message)
    return result[0]
st.header('Spam Detection')
inpu_msg=st.text_input('Enter message here')
if st.button('Validate'):
    output=predict(inpu_msg)
    if output=='Spam':
        st.error("This is Spam")
    else:
        st.success('This is Not Spam')



