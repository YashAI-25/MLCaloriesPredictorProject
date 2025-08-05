import pandas as pd
import numpy as np 
import seaborn as sns
import matplotlib.pyplot as plt
import pickle 
data1=pd.read_csv("C:\My Vs Code Projects\MyPythonProjects\AIMLproject\Recenttasks\calories.csv")
data2=pd.read_csv("C:\My Vs Code Projects\MyPythonProjects\AIMLproject\Recenttasks\exercise.csv")
df=data1.merge(data2,how='right', on='User_ID')
print(df.shape)
print(df.head())
print(df.info())
print(df.describe())
# remove column user id 
df.drop(columns=['User_ID'],inplace=True,axis=1)
print(df.head())
print(df.shape)
# EDA start
print(df.select_dtypes(include='number').corr())
from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()
gender=le.fit_transform(df['Gender'])
print(gender)
df["Genders"]=gender
print(df)
# drop colum gendere
df.drop(columns=['Gender'],inplace=True,axis=1)
print(df)
sns.barplot(x=df['Age'],y=df['Calories'],palette="viridis")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()
sns.barplot(x=df['Duration'],y=df['Calories'],palette="plasma")
plt.xticks(rotation=45)
plt.tight_layout()  
plt.show()
sns.barplot(x=df['Height'],y=df['Calories'] ,palette="plasma")
plt.xticks(rotation=90)
plt.tight_layout()
plt.title("hight with calories")
plt.xlabel('Height')
plt.ylabel('Calories')
plt.show()
sns.heatmap(df.corr(),cmap='cividis',annot=True)
plt.tight_layout()
plt.show()
print(df.corr())
# train part start
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression,Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score,mean_absolute_error
from sklearn.pipeline import Pipeline
X=df.drop(columns=['Calories'],axis=1)
# print(x.sample(5))

y=df['Calories']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
print("X_train",X_train)
print("X_test",X_test)
print('y_train',y_train)
print("y_test",y_test)

# piplining start 
pipe=Pipeline([
    ('step1',LinearRegression())
])
pipe.fit(X_train,y_train)
ypred=pipe.predict(X_test)
print("linear regression",ypred)
pipe1=Pipeline([
    ('step1',RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=1,
        max_features="sqrt",
        max_depth=30
    ))
])
pipe1.fit(X_train,y_train)
ypredRFR=pipe1.predict(X_test)
print("random forest resgression",ypredRFR)

# accuracy check
print(X.head())
print("accuracy check :",r2_score(y_test,ypred))
print("MAE :",mean_absolute_error(y_test,ypred))
print("Accuracy score RFR :",r2_score(y_test,ypredRFR))
print("MAE :",mean_absolute_error(y_test,ypredRFR))

# print("data values :")
print(df.head())
print("predict result  index 1",pipe1.predict(pd.DataFrame([{
    "Age":68,
    "Height":190.0,
    "Weight":94.0,
    "Duration":29.0,
    "Heart_Rate":105.0,
    "Body_Temp":40.8,
    "Genders":1
}])))
print("predict result  index 2",pipe1.predict(pd.DataFrame([{
    "Age":27,
    "Height":154.0,
    "Weight":58.0,
    "Duration":10.0,
    "Heart_Rate":81.0,
    "Body_Temp":39.8,
    "Genders":0
}])))
print(X.head())
# model saved to pkl file 
pickle.dump(pipe1,open("CaloriesModel.pkl","wb"))
pickle.dump(df,open("caloriesDF.pkl","wb"))

# hyper parameter tunnin 
# print("hypertunning start")
# from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
# rf=RandomForestRegressor()
# param_grid={
#     'n_estimators':[100,200,300,500],
#     'max_depth':[None,10,20,30,50],
#     'min_samples_leaf':[1,2,4],
#     'max_features':['sqrt','log2']
# }
# random_search=RandomizedSearchCV(
#     estimator=rf,
#     param_distributions=param_grid,
#     n_iter=20,
#     cv=5,
#     verbose=2,
#     n_jobs=1,
#     random_state=42)
# random_search.fit(X_train,y_train)
# print("best hyperparameter")
# print(random_search.best_params_)
# best_model=random_search.best_estimator_
# ypredhp=best_model.predict(X_test)
# print("R2 Score HP",r2_score(y_test,ypredhp))
# print("RMSE",np.sqrt(mean_absolute_error(y_test,ypredhp)))