##import numpy as np
##n=np.array([[10,20,30],[40,50,60],[70,80,90]])
##print(n.shape)

##..........................................
##import pandas as pd
##a={"area":[100,150,200,150],"rooms":[3,4,5,6],"bath":[2,2,3,3],"pr":[2000,28000,38000,5000]}
##d=pd.DataFrame(a)
##d["price_per_meter"]=d["pr"]/d["area"]
##print(d)
#import pandas as pd
#a={"area":[100,150,200,150],"rooms":[3,4,5,6],"bath":[2,2,3,3],"pr":[2000,28000,38000,5000]}
#d=pd.DataFrame(a)
#print(d.isnull().sum())
#import pandas as pd
#a={"area":[100,150,200,150],"rooms":[3,4,5,6],"bath":[2,2,3,3],"pr":[2000,28000,38000,5000]}
#d=pd.DataFrame(a)
#d["pr_meter"]=d["pr"]/d["area"]
#print(d)
#import pandas as pd
#a={"area":[100,150,200,150],"rooms":[3,4,5,6],"bath":[2,2,None,3],"pr":[2000,28000,38000,5000]}
#d=pd.DataFrame(a)
#print(d.isnull())
#import pandas as pd
#a={"area":[None,150,200,150],"rooms":[3,4,5,6],"bath":[2,2,3,3],"pr":[2000,28000,38000,5000]}
#d=pd.DataFrame(a)
#print(d.isnull().sum())
#import pandas as pd
#a={"area":[None,150,200,150],"rooms":[3,4,5,6],"bath":[2,2,3,3],"pr":[2000,28000,38000,5000]}
#d=pd.DataFrame(a)
#m=d["area"].mean()
#print(m)
#d["area"]=d["area"].fillna((m))
#print(d)
#import pandas as pd
#a={"area":[None,150,200,150],"rooms":[3,4,5,6],"bath":[2,2,3,3],"pr":[2000,28000,38000,5000]}
#d=pd.DataFrame(a)
#print(d.duplicated().sum())
#import pandas as pd
#a={"name":["ali","ahmed","omar","sara"],"gender":["male","male","male","female"]}
#d=pd.DataFrame(a)
#d_e=pd.get_dummies(d,columns=["gender"])
#print(d_e)
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score




##data = {
 ##   "Area": [120, 150, 180, 200, 250, 100, 170, 220, 140, 190],
  ##  "Rooms": [3, 4, 4, 5, 5, 2, 4, 5, 3, 4],
 #   "Bathrooms": [2, 2, 3, 3, 4, 1, 2, 3, 2, 3],
 #   "Age": [10, 8, 5, 4, 2, 15, 7, 3, 12, 6],
 #   "Price": [180000, 230000, 290000, 330000, 420000,
 #             140000, 260000, 370000, 200000, 310000]
#}

# 1. Create Dataset
data = {
    "Area": [
        120, 150, 180, 200, 250, 100, 170, 220, 140, 190,
        130, 160, 210, 240, 110, 175, 195, 230, 145, 260,
        125, 155, 185, 205, 245, 105, 165, 215, 135, 195,
        115, 145, 175, 225, 255,  95, 185, 235, 155, 210,
        140, 180, 220, 270, 115, 160, 200, 250, 130, 190,
        105, 135, 165, 195, 225, 275, 90, 125, 155, 185,
        215, 265, 115, 145, 175, 205, 235, 285, 100, 150,
        190, 230, 260, 120, 160, 200, 240, 280, 110, 140,
        180, 210, 250, 290, 95, 130, 170, 220, 255, 300,
        125, 165, 205, 245, 275, 105, 145, 185, 225, 265
    ],

    "Rooms": [
        3, 4, 4, 5, 5, 2, 4, 5, 3, 4,
        3, 3, 4, 5, 2, 4, 4, 5, 3, 5,
        3, 3, 4, 4, 5, 2, 3, 5, 3, 4,
        2, 3, 4, 5, 5, 2, 4, 5, 3, 4,
        3, 4, 5, 6, 2, 3, 4, 5, 3, 4,
        2, 3, 3, 4, 5, 5, 2, 3, 3, 4,
        4, 5, 2, 3, 4, 4, 5, 6, 2, 3,
        4, 5, 5, 2, 3, 4, 5, 5, 2, 3,
        4, 4, 5, 6, 2, 3, 4, 5, 5, 6,
        3, 3, 4, 5, 5, 2, 3, 4, 5, 5
    ],

    "Bathrooms": [
        2, 2, 3, 3, 4, 1, 2, 3, 2, 3,
        1, 2, 3, 3, 1, 2, 2, 3, 2, 4,
        2, 2, 3, 3, 4, 1, 2, 3, 2, 3,
        1, 2, 2, 3, 4, 1, 3, 3, 2, 3,
        2, 3, 3, 4, 1, 2, 3, 4, 2, 3,
        1, 2, 2, 2, 3, 4, 1, 1, 2, 2,
        3, 3, 1, 2, 2, 3, 3, 4, 1, 2,
        2, 3, 4, 1, 2, 3, 3, 4, 1, 2,
        2, 3, 3, 4, 1, 2, 2, 3, 4, 4,
        1, 2, 3, 3, 4, 1, 2, 2, 3, 4

    ],

    "Age": [
        10, 8, 5, 4, 2, 15, 7, 3, 12, 6,
        9, 6, 4, 2, 14, 5, 8, 3, 11, 1,
        12, 7, 6, 3, 2, 16, 9, 4, 10, 5,
        13, 8, 6, 3, 1, 18, 7, 2, 9, 4,
        11, 5, 3, 1, 15, 8, 4, 2, 12, 6,
        14, 9, 6, 5, 3, 2, 20, 12, 8, 7,
        4, 2, 16, 10, 5, 4, 2, 1, 18, 11,
        7, 3, 2, 15, 9, 6, 3, 1, 17, 12,
        8, 5, 3, 1, 22, 13, 7, 4, 2, 1,
        10, 6, 4, 2, 1, 19, 11, 7, 3, 2
    ],

    "Price": [
        180000, 230000, 290000, 330000, 420000,
        140000, 260000, 370000, 200000, 310000,
        190000, 240000, 320000, 390000, 150000,
        280000, 300000, 380000, 210000, 440000,
        185000, 235000, 295000, 335000, 415000,
        145000, 255000, 365000, 195000, 315000,
        175000, 220000, 285000, 375000, 425000,
        135000, 305000, 395000, 225000, 340000,
        205000, 300000, 390000, 470000, 155000,
        245000, 325000, 430000, 190000, 310000,
        195000, 265000, 310000, 360000, 420000,
        495000, 160000, 235000, 290000, 345000,
        395000, 475000, 205000, 275000, 335000,
        385000, 435000, 520000, 180000, 280000,
        350000, 430000, 475000, 215000, 295000,
        370000, 440000, 505000, 195000, 265000,
        335000, 390000, 455000, 525000, 165000,
        250000, 325000, 410000, 470000, 540000,
        240000, 310000, 385000, 450000, 500000,
        185000, 270000, 345000, 420000, 480000
    ]
}

df = pd.DataFrame(data)

print("Dataset:")
print(df)


# 2. Define Features and Target

X = df[["Area", "Rooms", "Bathrooms", "Age"]]

y = df["Price"]


# 3. Split Data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# 4. Create Model

model = LinearRegression()


# 5. Train Model

model.fit(X_train, y_train)

import joblib

joblib.dump(model,filename ="house_model.pkl")



# 6. Display Model Parameters

print("\nIntercept:")
print(model.intercept_)

print("\nCoefficients:")
print(model.coef_)


# 7. Make Predictions

y_pred = model.predict(X_test)


# 8. Display Actual and Predicted Values

print("\nActual Prices:")
print(y_test.values)

print("\nPredicted Prices:")
print(y_pred)


# 9. Evaluate Model

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)


print("\nModel Evaluation")

print("MAE:", mae)

print("MSE:", mse)

print("R2 Score:", r2)

# 10. Predict New House Price

print("\nEnter New House Information")

area = int(input("Enter Area: "))

rooms = int(input("Enter Rooms: "))

bathrooms = int(input("Enter Bathrooms: "))

age = int(input("Enter Age: "))


# Create New House Data

new_house = pd.DataFrame(
    [[area, rooms, bathrooms, age]],
    columns=["Area", "Rooms", "Bathrooms", "Age"]
)


# Predict House Price

new_price = model.predict(new_house)


# Display Result

print("\nNew House Information:")
print(new_house)

print("\nPredicted House Price:")
print("Price",round(new_price[0],2),"LYD")