from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = Flask(__name__)

# Load dataset
data = pd.read_csv("weather_prediction.csv")
data.columns = data.columns.str.strip()

# Encode target
le = LabelEncoder()
data['Weather_condition'] = le.fit_transform(data['Weather_condition'])

# Features & target
X = data[['Avg_Temperature (°C)', 'Humidity (%)']]
y = data['Weather_condition']

# Train model
# Split data for training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Calculate accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# Get city list (10 cities from dataset)
cities = sorted(data['City'].unique().tolist())[:10]

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    weather_condition = None
    model_accuracy = None
    city_selected = None
    date_input = None
    temperature_input = None
    humidity_input = None

    if request.method == "POST":
        city = request.form["city"]
        date = request.form["date"]
        temp = float(request.form["temperature"])
        humidity = float(request.form["humidity"])

        input_data = np.array([[temp, humidity]])
        result = model.predict(input_data)
        weather = le.inverse_transform(result)[0]

        prediction = f"On {date}, the predicted weather in {city} is: {weather}"
        weather_condition = weather
        model_accuracy = f"{accuracy * 100:.2f}%"
        # preserve inputs to show them back in the form
        city_selected = city
        date_input = date
        temperature_input = temp
        humidity_input = humidity

    return render_template(
        "index.html",
        cities=cities,
        prediction=prediction,      
        weather_condition=weather_condition,
        accuracy=model_accuracy,
        city_selected=city_selected,
        date_input=date_input,
        temperature_input=temperature_input,
        humidity_input=humidity_input
    )

if __name__ == "__main__":
    app.run(debug=True)

#git init
#git add .
#git commit -m "Initial commit"