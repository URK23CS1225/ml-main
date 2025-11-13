import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

df=pd.read_csv("iris.csv")
x=df.iloc[:,0:-1]
LE=LabelEncoder()
y=LE.fit_transform(df.iloc[:,-1])

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.25,random_state=42)
RD=RandomForestClassifier(n_estimators=200,random_state=42)

RD.fit(x_train,y_train)
y_pred=RD.predict(x_test)

with open ("RD.pkl","wb") as f:
    pickle.dump(RD,f)

with open ("LE.pkl","wb") as f:
    pickle.dump(LE,f)

