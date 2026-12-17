import os
import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_PATH = os.path.join(BASE_DIR, "cities_magicbricks_rental_prices.csv")
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")


def train_and_save_model(data_path=DEFAULT_DATA_PATH, model_path=DEFAULT_MODEL_PATH, verbose=True):
    """Train the rental price pipeline from CSV data and save the model bundle."""
    df = pd.read_csv(data_path)

    X = df[["city", "locality", "furnishing", "area", "beds", "bathrooms", "balconies"]]
    y = df["rent"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    num_features = ["area", "beds", "bathrooms", "balconies"]
    cat_features = ["city", "locality", "furnishing"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
        ]
    )

    if verbose:
        print("Training model....")
    pipeline.fit(X_train, y_train)

    if verbose:
        y_pred = pipeline.predict(X_test)
        print(f"Mean absolute error(MAE): ₹{mean_absolute_error(y_test, y_pred):,.2f}")
        print(f"R² Score: {r2_score(y_test, y_pred):.4f}")

    options = {
        "cities": sorted(df["city"].dropna().unique().tolist()),
        "city_locality_map": df.groupby("city")["locality"].unique().apply(lambda x: sorted(list(x))).to_dict(),
        "furnishing_types": sorted(df["furnishing"].dropna().unique().tolist()),
    }

    model_bundle = {
        "pipeline": pipeline,
        "options": options,
        "sklearn_version": sklearn.__version__,
    }

    try:
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model_bundle, model_path)
        if verbose:
            print(f"Model pipeline and metadata successfully saved to {model_path}")
    except OSError as e:
        if verbose:
            print(f"Warning: could not save model to {model_path}: {e}")

    return model_bundle


if __name__ == "__main__":
    train_and_save_model()
