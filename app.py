from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("house_price_model.pkl")
scaler = joblib.load("house_price_scaler.pkl")


# ---------------- HOME PAGE ----------------
@app.route("/")
def home():
    return render_template("index.html")


# ---------------- PREDICTION ----------------
@app.route("/predict", methods=["POST"])
def predict():

    # Get values from HTML form
    lot_area = float(request.form["LotArea"])
    overall_qual = float(request.form["OverallQual"])
    overall_cond = float(request.form["OverallCond"])
    year_built = float(request.form["YearBuilt"])
    gr_liv_area = float(request.form["GrLivArea"])
    total_bsmt_sf = float(request.form["TotalBsmtSF"])
    full_bath = float(request.form["FullBath"])
    bedroom_abv_gr = float(request.form["BedroomAbvGr"])
    fireplaces = float(request.form["Fireplaces"])
    garage_cars = float(request.form["GarageCars"])
    garage_area = float(request.form["GarageArea"])

    kitchen_qual = request.form["KitchenQual"]
    neighborhood = request.form["Neighborhood"]
    garage_type = request.form["GarageType"]
    sale_condition = request.form["SaleCondition"]

    # Create input DataFrame
    input_data = pd.DataFrame({
        "LotArea": [lot_area],
        "OverallQual": [overall_qual],
        "OverallCond": [overall_cond],
        "YearBuilt": [year_built],
        "GrLivArea": [gr_liv_area],
        "TotalBsmtSF": [total_bsmt_sf],
        "FullBath": [full_bath],
        "BedroomAbvGr": [bedroom_abv_gr],
        "Fireplaces": [fireplaces],
        "GarageCars": [garage_cars],
        "GarageArea": [garage_area],
        "KitchenQual": [kitchen_qual],
        "Neighborhood": [neighborhood],
        "GarageType": [garage_type],
        "SaleCondition": [sale_condition]
    })

    # Encode categorical columns
    categorical_cols = [
        "KitchenQual",
        "Neighborhood",
        "GarageType",
        "SaleCondition"
    ]

    input_data = pd.get_dummies(
        input_data,
        columns=categorical_cols,
        drop_first=True
    )

    # Get the exact feature names used during model training
    if hasattr(model, "feature_names_in_"):
        model_features = list(model.feature_names_in_)

        # Add missing columns and arrange columns
        input_data = input_data.reindex(
            columns=model_features,
            fill_value=0
        )

    # Numeric columns that were scaled during training
    numeric_cols = [
        "LotArea",
        "OverallQual",
        "OverallCond",
        "YearBuilt",
        "GrLivArea",
        "TotalBsmtSF",
        "FullBath",
        "BedroomAbvGr",
        "Fireplaces",
        "GarageCars",
        "GarageArea"
    ]

    # Scale numeric features
    input_data[numeric_cols] = scaler.transform(
        input_data[numeric_cols]
    )

    # Make prediction
    prediction = model.predict(input_data)[0]

    # Format prediction
    prediction = round(prediction, 2)

    return render_template(
        "index.html",
        prediction=prediction
    )


# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True)