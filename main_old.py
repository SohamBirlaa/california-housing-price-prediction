import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

# 1. load the dataset

housing = pd.read_csv("housing.csv")

# 2. create a stratified test set

housing['income_cat'] = pd.cut(housing["median_income"],
                               bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
                               labels=[1, 2, 3, 4, 5])
split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index, test_index in split.split(housing, housing['income_cat']):
    strat_train_set = housing.loc[train_index].drop("income_cat", axis=1) # we will work on this data
    strat_test_set = housing.loc[test_index].drop("income_cat", axis=1) # set aside the test data

# we will work on the copy of training data
housing = strat_train_set.copy()

# 3. seprate features and labels
housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value", axis=1)

#print(housing, housing_labels)

# 4. list the numerical and categorical columns
num_attribs = housing.drop("ocean_proximity",axis=1).columns.tolist()
cat_attribs = ["ocean_proximity"]

# 5. lets make the pipeline

# for numerical columns
num_pipline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

#for categorical columns
cat_pipline = Pipeline([
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# construct the full pipeline
full_pipeline = ColumnTransformer([
    ("num", num_pipline, num_attribs),
    ("cat", cat_pipline, cat_attribs)

])

#6. transform the data
housing_prepared = full_pipeline.fit_transform(housing)
#print(housing_prepared)

#7.  train the model

#linear regression model
lin_reg = LinearRegression()
lin_reg.fit(housing_prepared, housing_labels)
lin_preds = lin_reg.predict(housing_prepared)
lin_rmse = root_mean_squared_error(housing_labels, lin_preds)
print(f"the root mean squared error for linear regression is {lin_rmse}")

lin_rmses = -cross_val_score(lin_reg, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error", cv=10)
print("linear regresssion cv rmses : ", lin_rmses)
print("\n cross-validation performance (linear regression) : ")
print(pd.Series(lin_rmses).describe())

#decision tree model
dec_reg = DecisionTreeRegressor()
dec_reg.fit(housing_prepared, housing_labels)
dec_preds = dec_reg.predict(housing_prepared)
dec_rmse = root_mean_squared_error(housing_labels, dec_preds)
print(f"the root mean squared error for decision tree regressor is {dec_rmse}")

dec_rmses = -cross_val_score(dec_reg, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error", cv=10)
print("decison tree regressor cv rmses : ", dec_rmses)
print("\n cross-validation performance (decision tree regressor) : ")
print(pd.Series(dec_rmses).describe())

#random forest regressor
rad_reg = RandomForestRegressor()
rad_reg.fit(housing_prepared, housing_labels)
rad_preds = rad_reg.predict(housing_prepared)
rad_rmse = root_mean_squared_error(housing_labels, rad_preds)
print(f"the root mean squared error for random forest regressor is {rad_rmse}")

rad_rmses = -cross_val_score(rad_reg, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error", cv=10)
print("random forest regressor cv rmses : ", rad_rmses)
print("\n cross-validation performance (random forest regressor) : ")
print(pd.Series(rad_rmses).describe())
