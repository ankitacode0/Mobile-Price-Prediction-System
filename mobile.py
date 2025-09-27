import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

st.set_page_config(page_title="Mobile Price & Category Predictor", layout="wide")
st.title("Mobile Price & Category Predictor")
st.write("Enter mobile specifications to predict both the **exact price** and **price category**.")

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("mobile_dataset_final.csv")
    df.rename(columns={
        "blue": "bluetooth",
        "int_memory": "internal_memory",
        "fc": "front_camera_mp",
        "pc": "primary_camera_mp",
        "sc_h": "sensor_height",
        "sc_w": "sensor_width",
        "ram": "ram_gb",
        "battery_power": "battery_mah",
        "clock_speed": "cpu_speed_ghz",
        "talk_time": "talktime_hours"
    }, inplace=True)
    df["price_range"] = pd.cut(df["price"], bins=[0, 9000, 20000, 40000, float("inf")], labels=[0, 1, 2, 3]).astype(int)
    return df

df = load_data()

features = [col for col in df.columns if col not in ("price", "price_range")]
cat_cols = df.select_dtypes(include="object").columns.tolist()
num_cols = [col for col in features if col not in cat_cols and col != "bluetooth"]

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])
preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])

model_price = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))
])
model_range = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
])

X = df[features]
y_price = df["price"]
y_range = df["price_range"]
X_train, _, y_train_price, _ = train_test_split(X, y_price, test_size=0.2, random_state=42)
X_train, _, y_train_range, _ = train_test_split(X, y_range, test_size=0.2, random_state=42)
model_price.fit(X_train, y_train_price)
model_range.fit(X_train, y_train_range)

# Streamlit UI
with st.form("predict_form"):
    st.subheader("Enter Mobile Specifications")
    input_data = {}

    label_map = {
        "brand": "Brand",
        "os": "Operating System",
        "screen_size": "Screen Size (inches)",
        "px_height": "Pixel Height",
        "px_width": "Pixel Width",
        "touch_screen": "Touch Screen",
        "ram_gb": "RAM (GB)",
        "internal_memory": "Internal Storage (GB)",
        "storage_type": "Storage Type",
        "battery_mah": "Battery Capacity (mAh)",
        "cpu_speed_ghz": "CPU Clock Speed (GHz)",
        "bluetooth": "Bluetooth",
        "dual_sim": "Dual SIM Support",
        "wifi": "WiFi Support",
        "five_g": "5G Support",
        "network_2G": "2G Support",
        "network_3G": "3G Support",
        "network_4G": "4G Support",
        "front_camera_mp": "Front Camera (MP)",
        "primary_camera_mp": "Primary Camera (MP)",
        "sensor_height": "Sensor Height (cm)",
        "sensor_width": "Sensor Width (cm)",
        "talktime_hours": "Talk Time (hours)",
        "model_year": "Model Year"
    }

    for col in features:
        label = label_map.get(col, col.replace("_", " ").title())

        if col == "model_year":
            input_data[col] = st.number_input(label, min_value=2000, max_value=2025, value=2023)
        elif col == "bluetooth":
            bt = st.selectbox("Bluetooth", ["Yes", "No"])
            input_data["bluetooth"] = 1 if bt == "Yes" else 0
        elif col in cat_cols:
            input_data[col] = st.selectbox(label, sorted(df[col].unique()))
        elif df[col].dtype == "float64":
            input_data[col] = st.slider(label, float(df[col].min()), float(df[col].max()), float(df[col].mean()))
        else:
            input_data[col] = st.number_input(label, int(df[col].min()), int(df[col].max()), int(df[col].mean()))

    submitted = st.form_submit_button("Predict Price")

if submitted:
    input_df = pd.DataFrame([input_data])
    pred_price = model_price.predict(input_df)[0]
    pred_range = model_range.predict(input_df)[0]
    price_ranges = {
        0: "Low Cost (₹2000 – ₹9000)",
        1: "Medium Cost (₹9100 – ₹20000)",
        2: "High Cost (₹21000 – ₹40000)",
        3: "Very High Cost (₹41000+)"
    }
    st.success(f"Estimated Price: ₹{int(pred_price)}")
    st.info(f"Price Category: {price_ranges[int(pred_range)]}")
