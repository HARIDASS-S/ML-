import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("Housing.csv")

# Convert yes/no columns
mv = ["mainroad","guestroom","basement","hotwaterheating","airconditioning","prefarea"]
df[mv] = df[mv].replace({'yes':1, 'no':0})

# Convert furnishingstatus
df['furnishingstatus'] = df['furnishingstatus'].replace({
    'furnished': 9,
    'semi-furnished': 8,
    'unfurnished': 7
})

# Scaling
scaler = StandardScaler()
df[['price','area']] = scaler.fit_transform(df[['price','area']])

# Split data
X = df.drop('price', axis=1)
y = df['price']

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=4
)

# Train model
model = LinearRegression()
model.fit(x_train, y_train)

# Accuracy
pred = model.predict(x_test)
print("Accuracy:", r2_score(y_test, pred))

# Save model and scaler
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("Model & Scaler saved successfully!")
