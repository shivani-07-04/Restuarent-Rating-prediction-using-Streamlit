from flask import Flask, request, render_template
import pandas as pd

app = Flask(__name__)

# Temporary hardcoded dropdown values (replace with actual encoder values once working)
options = {
    "cuisines": {
        "North Indian": 0,
        "Chinese": 1,
        "South Indian": 2,
        "Continental": 3,
        "Cafe": 4
    },
    "listed_in_type": {
        "Buffet": 0,
        "Cafes": 1,
        "Delivery": 2,
        "Desserts": 3,
        "Pubs and bars": 4
    },
    "location": {
        "Indiranagar": 0,
        "Whitefield": 1,
        "Jayanagar": 2,
        "MG Road": 3
    },
    "rest_type": {
        "Casual Dining": 0,
        "Quick Bites": 1,
        "Cafe": 2,
        "Bakery": 3,
        "Bar": 4
    }
}

# Dummy model prediction function
def dummy_predict(input_df):
    # This just returns a fake rating based on number of votes
    return min(5.0, 2.5 + input_df['votes'].iloc[0] / 100)

@app.route("/", methods=["GET"])
def home():
    return render_template("home.html", options=options)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        cuisine = int(request.form["Cuisine"])
        online_order = float(request.form["online-order"])
        table_booking = float(request.form["table-booking"])
        votes = float(request.form["votes"])
        approx_cost = float(request.form["approx-cost"])
        restaurant_type = int(request.form["Restaurant_Type"])
        listed_type = int(request.form["listed_in_restaurant_type"])

        input_df = pd.DataFrame([{
            "online_order": online_order,
            "book_table": table_booking,
            "votes": votes,
            "cuisines": cuisine,
            "approx_cost(for two people)": approx_cost,
            "listed_in(type)": listed_type,
            "type": restaurant_type
        }])

        predicted_rating = dummy_predict(input_df)

        return render_template("home.html", options=options,
                               prediction_text=f"⭐ Predicted Rating: {predicted_rating:.2f}")
    except Exception as e:
        return render_template("home.html", options=options,
                               prediction_text=f"⚠️ Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True, port=5050)




