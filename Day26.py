
#feature scaling
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

data = "https://raw.githubusercontent.com/rajendra0968jangid/Ds-Arya/main/extended_salary_data.csv"
#dataframe
df = pd.read_csv(data)
print(df)

#standard scalling
scaler = StandardScaler()
df['experience'] = scaler.fit_transform(df[['experience']]) # double bracket bcz pass in 2d
print(df)

#split data
X = df[['experience']] #capital X (small me bhi issue nahi)
y = df['salary']

print(X)
print(y)
#graph
# plt.plot(data["experience"], data["salary"], marker='o', linewidth=2)
# plt.title("Salary vs Experience")
# plt.xlabel("Experience")
# plt.ylabel("Salary")
# plt.show()

#train test split
x_train,x_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
print("x train: ",x_train)
print("x test: ",x_test)
print("y train: ", y_train)
print("y test: ", y_test)
 
 #simple linear reg
from sklearn.linear_model import LinearRegression

#model fit
model =  LinearRegression()
model.fit(x_train,y_train) #2d
#input from user
user = int(input("Enter your experience: "))

#model prediction
new_data = {
    "experience":[user]
}

df1 = pd.DataFrame(new_data)
print(df1)
pred_data = model.predict(df1)
print(pred_data[0])