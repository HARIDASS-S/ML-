import yfinance as yf
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Download data
df = yf.download("AAPL", start='2023-01-01', end='2024-01-01', interval='1wk')

# Drop any rows with missing values
df = df.dropna()

# Features and target
X = df[['Open', 'High', 'Low', 'Volume']]
y = df['Close']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
x_train, x_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=4
)

# Train model
model = LinearRegression()
model.fit(x_train, y_train)

# Accuracy
pred = model.predict(x_test)
print("Accuracy (R2 Score):", r2_score(y_test, pred))

# Save model and scaler
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("Model & Scaler saved successfully!")


# ============================
# Take input from user for prediction
# ============================



def predict_close(Open, High, Low, Volume):
    # Load model and scaler
    model = pickle.load(open("model.pkl", "rb"))
    scaler = pickle.load(open("scaler.pkl", "rb"))

    # Convert user input into DataFrame
    data = pd.DataFrame([[Open, High, Low, Volume]],
                        columns=['Open', 'High', 'Low', 'Volume'])

    # Scale input
    data_scaled = scaler.transform(data)

    # Predict Close price
    prediction = model.predict(data_scaled)

    return float(prediction[0][0])
import gradio as gr
interface = gr.Interface(
    fn=predict_close,

    inputs=[
        gr.Number(label="Open Price"),
        gr.Number(label="High Price"),
        gr.Number(label="Low Price"),
        gr.Number(label="Volume")
    ],

    outputs=gr.Number(label="Predicted Close Price"),

    title="📈 Apple Stock Close Price Predictor",

    description="Enter Open, High, Low, and Volume values to predict Close price"
)
interface.launch()
