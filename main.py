import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score



data=pd.read_csv("data.csv")
print(data.head())

x=data[["Height", "Weight"]]
y=data["Gender"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)


# model=LogisticRegression()
model=DecisionTreeClassifier()
model.fit(x_train, y_train)

y_pred =  model.predict(x_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print(model.predict([[165, 60]]))

