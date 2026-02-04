from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")
@app.route("/test")
def test():
    return "Flask is working"


@app.route("/predict", methods=["GET", "POST"])
def predict():

    # If someone opens /predict directly
    if request.method == "GET":
        return render_template("index.html")

    # POST request from form
    try:
        area = float(request.form["area"])
        bedrooms = int(request.form["bedrooms"])
        bathrooms = int(request.form["bathrooms"])
        stories = int(request.form["stories"])
        parking = int(request.form["parking"])
        mainroad = int(request.form["mainroad"])
        guestroom = int(request.form["guestroom"])
        basement = int(request.form["basement"])
        hotwaterheating = int(request.form["hotwaterheating"])
        airconditioning = int(request.form["airconditioning"])
        prefarea = int(request.form["prefarea"])
        furnishingstatus = int(request.form["furnishingstatus"])

        # scale area only
        area_scaled = scaler.transform([[0, area]])[0][1]

        features = np.array([[area_scaled, bedrooms, bathrooms, stories,
                              mainroad, guestroom, basement,
                              hotwaterheating, airconditioning,
                              parking, prefarea, furnishingstatus]])

        prediction = model.predict(features)

        return render_template(
            "index.html",
            prediction_text=f"Predicted House Price (scaled): {prediction[0]:.2f}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text="Error: Invalid input values"
        )

if __name__ == "__main__":
    app.run(debug=True)
