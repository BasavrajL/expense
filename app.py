from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, 'model.pkl'), 'rb') as f:
    payload = pickle.load(f)

model        = payload['model']
encoders     = payload['encoders']
feature_cols = payload['feature_cols']
unique_vals  = payload['unique_vals']


def safe_encode(col, value):
    le = encoders[col]
    try:
        return int(le.transform([str(value)])[0])
    except ValueError:
        return 0


@app.route("/")
def index():
    return render_template(
        "index.html",
        area_types     = unique_vals['area_type'],
        availabilities = unique_vals['availability'],
        locations      = unique_vals['location'],
        sizes          = unique_vals['size'],
        societies      = unique_vals['society'],
    )


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    try:
        bath       = float(data["bath"])
        balcony    = float(data["balcony"])
        total_sqft = float(data["total_sqft"])
        area_enc   = safe_encode('area_type',    data["area_type"])
        avail_enc  = safe_encode('availability', data["availability"])
        loc_enc    = safe_encode('location',     data["location"])
        size_enc   = safe_encode('size',         data["size"])
        soc_enc    = safe_encode('society',      data["society"])

        features = np.array([[bath, balcony, total_sqft,
                               area_enc, avail_enc, loc_enc, size_enc, soc_enc]])
        prediction = model.predict(features)[0]
        price_lakh = round(float(max(prediction, 0)), 2)
        return jsonify({"success": True, "price": price_lakh})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)
