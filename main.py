import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

housing = pd.read_csv("housing.csv")

def create_clean_data(housing):
    # Remove houses with null values

    housing = housing[housing["total_bedrooms"].isnull() == False]

    # We lost 207 Houses

    # Drop Water Prox
    housing = housing.drop(columns="ocean_proximity")

    return housing

housing = create_clean_data(housing)

x = housing.drop(columns=["median_house_value"])
y = housing["median_house_value"]


# Creates train and test sets using train test split
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2, random_state=400)

# Pipeline to preprocess and set up model
model = Pipeline([
    ("poly" , PolynomialFeatures() ),
    ("gbr", HistGradientBoostingRegressor(max_iter=300, learning_rate=.1))
])
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
r2 = r2_score(y_test,y_pred)
print(f"R2 Score: {r2}")    

# Base line was .64459
# After Poly was .704186
# After switch the HistGBR .83658
# After Hypertuning .84348





