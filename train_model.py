import pandas as pd
import os
import joblib
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

df=pd.read_csv("cities_magicbricks_rental_prices.csv")

X=df[["city", "locality", "furnishing", "area", "beds", "bathrooms", "balconies"]]
y=df["rent"]

X_train, X_test, y_train, y_test=train_test_split(X, y, test_size=0.2, random_state=42)

num_features=["area", "beds", "bathrooms", "balconies"]
cat_features=["city", "locality", "furnishing"]

preprocessor=ColumnTransformer(transformers=[("num", StandardScaler(), num_features), ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)])

pipeline=Pipeline(steps=[("preprocessor", preprocessor), ("regressor", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))])

print("Training model....")
pipeline.fit(X_train, y_train)

y_pred=pipeline.predict(X_test)
print(f"Mean absolute error(MAE): ₹{mean_absolute_error(y_test, y_pred):,.2f}")
print(f"R² Score: {r2_score(y_test, y_pred):.4f}")

os.makedirs("models", exist_ok=True)

options = {
    "cities": sorted(df["city"].dropna().unique().tolist()),
    "city_locality_map": df.groupby("city")["locality"].unique().apply(lambda x: sorted(list(x))).to_dict(),
    "furnishing_types": sorted(df["furnishing"].dropna().unique().tolist())
}

model_bundle = {
    "pipeline": pipeline,
    "options": options
}

joblib.dump(model_bundle, "models/model.pkl")
print("Model pipeline and metadata successfully saved to models/model.pkl")