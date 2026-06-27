# Project : House Price Prediction using Multiple Linear Regression
# Author  : Nidhi Jayaswal

# Import Libraries
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


url = "https://raw.githubusercontent.com/nidhijayaswal/project__/main/dataset_2.csv"
df = pd.read_csv(url)

print("--- First 5 Rows ---")
print(df.head())

print("\n--- Columns ---")
print(df.columns.tolist())

# Handle Missing Values & Column Case Standardization

df.columns = df.columns.str.replace("Area_SqFt", "Area_Sqft")

# Fill missing values 
numeric_columns = ["Area_Sqft", "Rooms", "Build_Year", "Price"]
for column in numeric_columns:
    if column in df.columns:
        df[column] = df[column].fillna(df[column].mean())




X = df[["Area_Sqft", "Rooms", "Build_Year"]]
y = df["Price"]



# Train Test Split


X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y, 
    test_size=0.2, 
    random_state=3
)

# Model Training


model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel Trained Successfully")

# Prediction

new_data = pd.DataFrame({
    "Area_Sqft": [2200],
    "Rooms": [3],
    "Build_Year": [2018]
})

prediction = model.predict(new_data)

print("\nPredicted Price")
print(f"${prediction[0]:,.2f}")

# Seaborn Graphs

sns.pairplot(df[["Area_Sqft", "Rooms", "Build_Year", "Price"]])
plt.show()

plt.figure(figsize=(6, 5))
sns.heatmap(
    df[["Area_Sqft", "Rooms", "Build_Year", "Price"]].corr(), 
    annot=True,
    cmap="Blues"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

sns.scatterplot(x="Area_Sqft", y="Price", data=df)
plt.show()

sns.scatterplot(x="Rooms", y="Price", data=df)
plt.show()




joblib.dump(model, "house_price_model.joblib")

print("Model Saved Successfully")