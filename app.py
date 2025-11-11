import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import tkinter as tk
from tkinter import messagebox

# Load dataset
data = pd.read_csv('advertising.csv')

# Features and target
X = data[['TV', 'Radio', 'Newspaper']]
y = data['Sales']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}

# Train and select best model
best_model = None
best_r2 = -np.inf

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    if r2 > best_r2:
        best_r2 = r2
        best_model = model
        best_model_name = name

# Save best model
joblib.dump(best_model, 'best_sales_model.pkl')

# Load best model
loaded_model = joblib.load('best_sales_model.pkl')

# --- GUI Setup ---
def predict_sales():
    try:
        tv = float(tv_entry.get())
        radio = float(radio_entry.get())
        social = float(social_entry.get())
        prediction = loaded_model.predict([[tv, radio, social]])
        result_label.config(text=f"Predicted Sales ({best_model_name}): {prediction[0]:.2f}")
    except ValueError:
        messagebox.showerror("Input Error", "Please enter valid numeric values!")

# Create main window
root = tk.Tk()
root.title("Sales Prediction GUI")

# Labels and entries
tk.Label(root, text="TV Ad Spend:").grid(row=0, column=0, padx=10, pady=10)
tv_entry = tk.Entry(root)
tv_entry.grid(row=0, column=1, padx=10, pady=10)

tk.Label(root, text="Radio Ad Spend:").grid(row=1, column=0, padx=10, pady=10)
radio_entry = tk.Entry(root)
radio_entry.grid(row=1, column=1, padx=10, pady=10)

tk.Label(root, text="Newspaper Spend:").grid(row=2, column=0, padx=10, pady=10)
social_entry = tk.Entry(root)
social_entry.grid(row=2, column=1, padx=10, pady=10)

# Predict button
predict_button = tk.Button(root, text="Predict Sales", command=predict_sales)
predict_button.grid(row=3, column=0, columnspan=2, pady=20)

# Result label
result_label = tk.Label(root, text="", font=("Helvetica", 14))
result_label.grid(row=4, column=0, columnspan=2, pady=10)

# Run GUI
root.mainloop()