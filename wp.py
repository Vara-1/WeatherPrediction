import warnings
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split  

#for vs code --> pip install  flask pandas numpy scikit-learn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# Load the dataset
file_path = "weather_prediction.csv"
weather_data = pd.read_csv(file_path)

# Clean column names to remove any extra spaces
weather_data.columns = weather_data.columns.str.strip()

# Encode the target variable (Weather_condition)
label_encoder = LabelEncoder()
weather_data['Weather_condition'] = label_encoder.fit_transform(
    weather_data['Weather_condition']
)

# Define features and target variable
X = weather_data[['Avg_Temperature (°C)', 'Humidity (%)']]
y = weather_data['Weather_condition']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Initialize and train the Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
rf_model.fit(X_train, y_train)

# Make predictions
y_pred = rf_model.predict(X_test)

# Model performance
accuracy = accuracy_score(y_test, y_pred)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Function to predict weather condition
def predict_weather(city, date, avg_temp, humidity):
    input_data = np.array([[avg_temp, humidity]])
    predicted_condition_numeric = rf_model.predict(input_data)
    predicted_condition = label_encoder.inverse_transform(
        predicted_condition_numeric
    )
    return city, date, predicted_condition[0]

# User inputs
city = input("Enter the city name: ")
date = input("Enter the date (DD-MM-YYYY): ")
avg_temp = float(input("Enter the average temperature (°C): "))
humidity = float(input("Enter the humidity (%): "))

# Prediction
predicted_city, predicted_date, predicted_weather = predict_weather(
    city, date, avg_temp, humidity
)
print("\nThe output is:")
print("Accuracy Score:", accuracy)
print(f"On {predicted_date}, the predicted weather condition in {predicted_city} is: {predicted_weather}")





