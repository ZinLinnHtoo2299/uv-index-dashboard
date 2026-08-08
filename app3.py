import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import sqlite3
import requests
import math
from datetime import datetime, timedelta
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go

# Retrain အတွက် လိုအပ်သော Libraries များ
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from sklearn.metrics import mean_squared_error

# ==========================================
# 1. PAGE CONFIGURATION & EXTERNAL ASSETS
# ==========================================
st.set_page_config(
    page_title="Yangon UV Index Forecast Dashboard",
    page_icon="☀️",
    layout="wide"
)

# Load External CSS File
css_path = Path("style.css")
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
else:
    st.markdown("""
        <style>
        .main { background-color: var(--bg-color); color: var(--text-primary); }
        .stMetric { background-color: var(--card-bg); padding: 15px; border-radius: 10px; }
        </style>
    """, unsafe_allow_html=True)

# Load External JS File via Streamlit Components
js_path = Path("script.js")
if js_path.exists():
    with open(js_path, "r", encoding="utf-8") as f:
        st.html(f"<script>{f.read()}</script>")
def render_uv_gauge(uv_val, time_str="15:00", location_str="Yangon"):
    if uv_val <= 2:
        status, color = "Low", "#10b981"
    elif uv_val <= 5:
        status, color = "Moderate", "#f59e0b"
    elif uv_val <= 7:
        status, color = "High", "#f97316"
    elif uv_val <= 10:
        status, color = "Very High", "#ef4444"
    else:
        status, color = "Extreme", "#a855f7"

    pos_percent = min(max((uv_val / 12) * 100, 0), 100)
    gauge_deg = int(min((uv_val / 12) * 360, 360))

    gauge_html = f"""
    <div class="uv-gauge-card">
        <div class="gauge-header">Now • {time_str} • {location_str}</div>
        <div class="gauge-circle-outer">
            <div class="gauge-circle" style="background: conic-gradient({color} 0deg {gauge_deg}deg, #1e293b {gauge_deg}deg 360deg);">
                <div class="gauge-inner">
                    <span class="gauge-number">{uv_val:.1f}</span>
                </div>
            </div>
        </div>
        <div class="gauge-status" style="color: {color};">{status}</div>
        <div class="spectrum-bar-wrapper">
            <div class="spectrum-bar">
                <div class="spectrum-dot" style="left: {pos_percent}%; border-color: {color};"></div>
            </div>
        </div>
        <div class="spectrum-legend">
            <div class="legend-item {'active' if uv_val <= 2 else ''}">
                <span class="dot-icon" style="background: #10b981;"></span>
                <span class="legend-range">0–2</span>
                <span class="legend-text">Low</span>
            </div>
            <div class="legend-item {'active' if 2 < uv_val <= 5 else ''}">
                <span class="dot-icon" style="background: #f59e0b;"></span>
                <span class="legend-range">3–5</span>
                <span class="legend-text">Moderate</span>
            </div>
            <div class="legend-item {'active' if 5 < uv_val <= 7 else ''}">
                <span class="dot-icon" style="background: #f97316;"></span>
                <span class="legend-range">6–7</span>
                <span class="legend-text">High</span>
            </div>
            <div class="legend-item {'active' if 7 < uv_val <= 10 else ''}">
                <span class="dot-icon" style="background: #ef4444;"></span>
                <span class="legend-range">8–10</span>
                <span class="legend-text">Very High</span>
            </div>
            <div class="legend-item {'active' if uv_val > 10 else ''}">
                <span class="dot-icon" style="background: #a855f7;"></span>
                <span class="legend-range">11+</span>
                <span class="legend-text">Extreme</span>
            </div>
        </div>
        <div class="protection-footer">
            Sun protection needed today: <strong>10:00–15:00</strong>
        </div>
    </div>
    """
    st.markdown(gauge_html, unsafe_allow_html=True)
# ==========================================
# 2. PATH DEFINITIONS
# ==========================================
BASE_DIR_YANGON = Path(r"D:\UV Index Prediction Project\Yangon_Division_UV_index")
BASE_DIR_BAGO = Path(r"D:\UV Index Prediction Project\Bago_Division_UV_index")

FORECAST_DIR = Path(r"D:\UV Index Prediction Project\forecast_data")
FORECAST_DIR.mkdir(parents=True, exist_ok=True)

DB_DIR = Path(r"D:\UV Index Prediction Project")
DB_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DB_DIR / "uv_database.db"

# တိုင်းဒေသကြီးအလိုက် Model နှင့် CSV Path များ သတ်မှတ်ခြင်း
REGIONS_CONFIG = {
    "YANGON Division": {
        "rf_model": BASE_DIR_YANGON / "models" / "final_rf_model.pkl",
        "xgb_model": BASE_DIR_YANGON / "models" / "final_xgb_model.pkl",
        "config": BASE_DIR_YANGON / "models" / "final_hybrid_config.json",
        "townships_csv": BASE_DIR_YANGON / "yangon_townships.csv",
    },
    "BAGO Division": {
        "rf_model": BASE_DIR_BAGO / "models" / "final_rf_model.pkl",
        "xgb_model": BASE_DIR_BAGO / "models" / "final_xgb_model.pkl",
        "config": BASE_DIR_BAGO / "models" / "final_hybrid_config.json",
        "townships_csv": BASE_DIR_BAGO / "bago_townships.csv",
    },
}
# ==========================================
# 3. DATABASE LOGGER FUNCTIONS
# ==========================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS forecast_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            township TEXT,
            forecast_time TEXT,
            predicted_uv REAL,
            temperature REAL,
            cloud_cover REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def log_predictions(township, result_df, features_df):
    init_db()
    conn = sqlite3.connect(DB_PATH)
    log_df = pd.DataFrame({
        'township': township,
        'forecast_time': result_df['Date & Time'].astype(str),
        'predicted_uv': result_df['Predicted UV Index'],
        'temperature': features_df.get('temperature_2m', 0.0),
        'cloud_cover': features_df.get('cloud_cover', 0.0)
    })
    log_df.to_sql('forecast_logs', conn, if_exists='append', index=False)
    conn.close()

# ==========================================
# 4. SOLAR GEOMETRY & AUTO-FETCH FUNCTIONS
# ==========================================
def calculate_solar_geometry(utc_index, latitude, longitude):
    day_of_year = utc_index.dt.dayofyear.to_numpy(dtype=float)
    decimal_hour = utc_index.dt.hour.to_numpy(dtype=float) + utc_index.dt.minute.to_numpy(dtype=float) / 60.0
    fractional_year = 2.0 * np.pi / 365.0 * (day_of_year - 1.0 + (decimal_hour - 12.0) / 24.0)
    
    eq_time = 229.18 * (0.000075 + 0.001868 * np.cos(fractional_year) - 0.032077 * np.sin(fractional_year) 
                        - 0.014615 * np.cos(2.0 * fractional_year) - 0.040849 * np.sin(2.0 * fractional_year))
    declination = (0.006918 - 0.399912 * np.cos(fractional_year) + 0.070257 * np.sin(fractional_year) 
                   - 0.006758 * np.cos(2.0 * fractional_year) + 0.000907 * np.sin(2.0 * fractional_year) 
                   - 0.002697 * np.cos(3.0 * fractional_year) + 0.00148 * np.sin(3.0 * fractional_year))
    
    true_solar_minutes = (decimal_hour * 60.0 + eq_time + 4.0 * float(longitude)) % 1440.0
    hour_angle = np.deg2rad(true_solar_minutes / 4.0 - 180.0)
    lat_rad = math.radians(float(latitude))
    
    cosine_zenith = (math.sin(lat_rad) * np.sin(declination) + math.cos(lat_rad) * np.cos(declination) * np.cos(hour_angle))
    cosine_zenith = np.clip(cosine_zenith, -1.0, 1.0)
    zenith = np.rad2deg(np.arccos(cosine_zenith))
    elevation = 90.0 - zenith
    
    eccentricity = 1.0 + 0.033 * np.cos(2.0 * np.pi * day_of_year / 365.0)
    ext_normal = 1367.0 * eccentricity
    ext_horizontal = np.maximum(ext_normal * np.maximum(cosine_zenith, 0.0), 0.0)
    return zenith, elevation, ext_horizontal

def fetch_township_forecast(township, lat, lon, elev):
    output_csv = FORECAST_DIR / f"{township}_7day_forecast_features.csv"
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m,relative_humidity_2m,dew_point_2m,pressure_msl,surface_pressure,"
                  "cloud_cover,cloud_cover_low,cloud_cover_mid,cloud_cover_high,wind_speed_10m,"
                  "wind_direction_10m,shortwave_radiation,direct_radiation,diffuse_radiation,direct_normal_irradiance",
        "timezone": "Asia/Yangon",
        "forecast_days": 7
    }
    
    try:
        response = requests.get(url, params=params, timeout=10)
        if response.status_code != 200:
            return False
            
        data = response.json()
        if "hourly" not in data:
            return False
            
        df = pd.DataFrame(data["hourly"])
        df["time"] = pd.to_datetime(df["time"])
        
        df["latitude"] = lat
        df["longitude"] = lon
        df["elevation_m"] = elev
        
        df["hour"] = df["time"].dt.hour
        df["month"] = df["time"].dt.month
        df["dayofyear"] = df["time"].dt.dayofyear
        
        time_utc = df["time"].dt.tz_localize("Asia/Yangon").dt.tz_convert("UTC")
        zenith, solar_el, ext_horiz = calculate_solar_geometry(time_utc, lat, lon)
        
        df["solar_zenith_angle"] = zenith
        df["solar_elevation_angle"] = solar_el
        df["extraterrestrial_horizontal_radiation"] = ext_horiz
        df["is_day"] = (zenith < 90.833).astype(int)
        
        denominator = df["extraterrestrial_horizontal_radiation"]
        df["clearness_index"] = np.where(denominator > 1.0, df["shortwave_radiation"] / denominator, 0.0)
        df["clearness_index"] = df["clearness_index"].clip(0.0, 2.0)
        
        df["temperature_dewpoint_spread"] = df["temperature_2m"] - df["dew_point_2m"]
        
        df["hour_sin"] = np.sin(2.0 * np.pi * df["hour"] / 24.0)
        df["hour_cos"] = np.cos(2.0 * np.pi * df["hour"] / 24.0)
        df["month_sin"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
        df["month_cos"] = np.cos(2.0 * np.pi * df["month"] / 12.0)
        df["dayofyear_sin"] = np.sin(2.0 * np.pi * df["dayofyear"] / 366.0)
        df["dayofyear_cos"] = np.cos(2.0 * np.pi * df["dayofyear"] / 366.0)
        
        wind_rad = np.deg2rad(df["wind_direction_10m"])
        df["wind_direction_sin"] = np.sin(wind_rad)
        df["wind_direction_cos"] = np.cos(wind_rad)
        
        df.to_csv(output_csv, index=False)
        return True
    except Exception:
        return False
    
# ==========================================
# 5. MODEL RETRAINING FUNCTION
# ==========================================
def trigger_model_retraining(region_name):
    # ၁။ Database သို့ ချိတ်ဆက်ပြီး Data များကို ဆွဲထုတ်ခြင်း
    conn = sqlite3.connect(DB_PATH)
    
    # Target UV Index ပါဝင်သော Training Data များကို ရယူခြင်း
    query = "SELECT * FROM township_uv_features WHERE uv_index IS NOT NULL"
    df = pd.read_sql_query(query, conn)
    conn.close()

    if len(df) < 500: # Training Data အနည်းဆုံး ပမာဏ စစ်ဆေးခြင်း
        return False, "Database ထဲတွင် Retrain လုပ်ရန် Data မလုံလောက်သေးပါ။"

    # ၂။ Config & Paths ပြင်ဆင်ခြင်း
    region_info = REGIONS_CONFIG[region_name]
    with open(region_info["config"], "r") as f:
        config = json.load(f)

    feature_cols = config["feature_cols"]
    X = df[feature_cols].fillna(0)
    y = df["uv_index"].fillna(0) # Target Variable

    # ၃။ Train/Test Split & Training
    train_size = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
    y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

    new_rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    new_rf.fit(X_train, y_train)

    new_xgb = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    new_xgb.fit(X_train, y_train)

    # ၄။ RMSE Evaluation
    w_rf, w_xgb = config["weight_rf"], config["weight_xgb"]
    new_preds = (w_rf * new_rf.predict(X_test)) + (w_xgb * new_xgb.predict(X_test))
    new_rmse = np.sqrt(mean_squared_error(y_test, new_preds))

    # ၅။ Model အသစ်များအား ပို့စ်လုပ်ထားသော Model File (.pkl) များပေါ်သို့ Overwrite သိမ်းဆည်းခြင်း
    joblib.dump(new_rf, region_info["rf_model"])
    joblib.dump(new_xgb, region_info["xgb_model"])
    
    # Streamlit Cache ကို ရှင်းထုတ်၍ မော်ဒယ်အသစ်ကို ချက်ချင်း Load လုပ်စေခြင်း
    st.cache_resource.clear()

    return True, f"{region_name} အတွက် Model Retraining အောင်မြင်ပါသည်! (New RMSE: {new_rmse:.4f})"

# ==========================================
# 6. CACHING DATA & MODELS
# ==========================================
@st.cache_data
def load_townships_df(csv_path):
    csv_path = Path(csv_path)
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df.columns = [col.lower() for col in df.columns]
        return df
    return None

def load_townships(csv_path):
    df = load_townships_df(csv_path)
    if df is not None:
        township_col = [col for col in df.columns if "township" in col]
        if township_col:
            townships = df[township_col[0]].dropna().unique().tolist()
            return sorted(townships)
    return []

@st.cache_resource
def load_models_and_config(rf_path, xgb_path, config_path):
    try:
        rf_model = joblib.load(rf_path)
        xgb_model = joblib.load(xgb_path)
        with open(config_path, "r") as f:
            config = json.load(f)
        return rf_model, xgb_model, config
    except Exception as e:
        return None, None, None
    
# ==========================================
# 7. PREDICTION FUNCTION & DYNAMIC UV CATEGORY
# ==========================================
def predict_uv_for_township(township, rf_model, xgb_model, config, townships_csv_path):
    df_townships = load_townships_df(townships_csv_path)
    lat, lon, elev = 16.8409, 96.1735, 5.0

    if df_townships is not None:
        match = df_townships[
            df_townships['township'].str.lower() == township.lower()
        ]
        if not match.empty:
            lat = float(match.iloc[0]['latitude'])
            lon = float(match.iloc[0]['longitude'])
            if 'elevation_m' in df_townships.columns:
                elev = float(match.iloc[0]['elevation_m'])

    input_file = FORECAST_DIR / f'{township}_7day_forecast_features.csv'

    # ---------------------------------------------------------
    # Real-time Freshness Check (ယနေ့ရက်စွဲ + နောက်ထပ် ၆ ရက်စာ စစ်ဆေးခြင်း)
    # ---------------------------------------------------------
    today_date = datetime.now().date()
    target_end_date = today_date + timedelta(days=6)

    need_download = True
    if input_file.exists():
        try:
            df_check = pd.read_csv(input_file)
            if not df_check.empty and 'time' in df_check.columns:
                df_check['time'] = pd.to_datetime(df_check['time'])

                # ဖိုင်၏ စတင်ရက်စွဲသည် ဒီနေ့ဖြစ်ပြီး အဆုံးရက်စွဲသည် (ဒီနေ့ + ၆ ရက်) အထိ ရောက် မှသာ Download မဆွဲပါ
                if (
                    df_check['time'].min().date() == today_date
                    and df_check['time'].max().date() >= target_end_date
                ):
                    need_download = False
        except Exception:
            need_download = True

    # ဒေတာဟောင်းနေပါက Open-Meteo မှ Real-time Data အသစ် Auto Download ဆွဲမည်
    if need_download:
        success = fetch_township_forecast(township, lat, lon, elev)
        if not success or not input_file.exists():
            return None

    df = pd.read_csv(input_file)
    df['time'] = pd.to_datetime(df['time'])

    # ---------------------------------------------------------
    # Real-time Filter: ယနေ့ 00:00 မှစ၍ ရှေ့သို့ ၇ ရက်စာကိုသာ သီးသန့် ရွေးထုတ်မည်
    # ---------------------------------------------------------
    today_start = pd.Timestamp(today_date)
    df = df[df['time'] >= today_start].reset_index(drop=True)

    if df.empty:
        return None

    # =========================================================
    # 🔽 SQLite Database သို့ Real-time Features Auto-Save လုပ်သည့် အပိုင်း 🔽
    # =========================================================
    try:
        db_path = r"D:\UV Index Prediction Project\uv_database.db"
        conn = sqlite3.connect(db_path)
        
        # Database ထဲတွင် မြို့နယ်အမည် ပါဝင်စေရန် Column အသစ် ထည့်ပေးခြင်း
        df_to_save = df.copy()
        df_to_save['township'] = township
        
        # Dataframe ကို SQLite table ထဲသို့ Auto-save ပြုလုပ်ခြင်း
        df_to_save.to_sql("township_uv_features", conn, if_exists="append", index=False)
        conn.commit()
        conn.close()
    except Exception as e:
        pass  # Auto-save မအောင်မြင်ပါကလည်း App မရပ်ဘဲ Prediction ဆက်လုပ်ပါမည်
    # =========================================================

    w_rf = config['weight_rf']
    w_xgb = config['weight_xgb']
    feature_cols = config['feature_cols']

    X = df.reindex(columns=feature_cols, fill_value=0)

    rf_preds = rf_model.predict(X)
    xgb_preds = xgb_model.predict(X)
    hybrid_preds = (w_rf * rf_preds) + (w_xgb * xgb_preds)

    hybrid_preds = np.clip(hybrid_preds, a_min=0.0, a_max=None)
    if 'is_day' in df.columns:
        hybrid_preds[df['is_day'] == 0] = 0.0

    result_df = pd.DataFrame({
        'Date & Time': df['time'],
        'Predicted UV Index': np.round(hybrid_preds, 2),
    })

    try:
        log_predictions(township, result_df, df)
    except Exception:
        pass

    return result_df

# Helper function for Dynamic UV Category & CSS Class Mapping
def get_uv_category(uv_val):
    if uv_val < 3.0:
        return "Low", "uv-low"
    elif uv_val < 6.0:
        return "Moderate", "uv-moderate"
    elif uv_val < 8.0:
        return "High", "uv-high"
    elif uv_val < 11.0:
        return "Very High", "uv-very-high"
    else:
        return "Extreme", "uv-extreme"

# ==========================================
# 8. UI & DASHBOARD LAYOUT
# ==========================================
def main():

    st.markdown("### ☀️ UV Index Forecast Dashboard")

    # Sidebar Control Panel
    st.sidebar.header("⚙️ System Control Panel")

    # 1. တိုင်း/ပြည်နယ် ရွေးချယ်ခြင်း
    selected_region = st.sidebar.selectbox(
        "🗺️ တိုင်း/ပြည်နယ် ရွေးချယ်ပါ:",
        options=list(REGIONS_CONFIG.keys()),
        index=0
    )

    region_info = REGIONS_CONFIG[selected_region]

    # 2. ရွေးချယ်ထားသော တိုင်းအလိုက် မြို့နယ် ရွေးချယ်ခြင်း
    # 2. ရွေးချယ်ထားသော တိုင်းအလိုက် မြို့နယ် ရွေးချယ်ခြင်း
    available_townships = load_townships(region_info["townships_csv"])

    # တိုင်းအလိုက် Default ပြသမည့် မြို့နယ်များ သတ်မှတ်ခြင်း
    default_township_map = {
        "YANGON Division": "Yangon",
        "BAGO Division": "Bago"
    }

    # ရွေးထားသော တိုင်း၏ Default မြို့နယ် Index ကို ရှာဖွေခြင်း
    target_default = default_township_map.get(selected_region, "")
    if target_default in available_townships:
        default_idx = available_townships.index(target_default)
    else:
        default_idx = 0

    selected_township = st.sidebar.selectbox(
        "📍 သိရှိလိုသော မြို့နယ်ကို ရွေးချယ်ပါ:",
        options=available_townships,
        index=default_idx if available_townships else None
    )
    # Secured Model Management (Admin Only)
    with st.sidebar.expander("🛠️ Model Management (Admin)"):
        admin_pass = st.text_input("Admin Password ထည့်ပါ", type="password")
        if admin_pass == "admin2299":
            if st.button("🔄 Retrain Model Now"):
                with st.spinner("Model ကို ပြန်လည်လေ့ကျင့်နေပါပြီ..."):
                    success, msg = trigger_model_retraining(selected_region)
                    if success: st.success(msg)
                    else: st.error(msg)
        else:
            st.info("🔒 Read-only mode: ONLY ADMIN ")

    # ရွေးထားသော တိုင်းအတွက် Model ဖိုင်များ Load လုပ်ခြင်း
    rf_model, xgb_model, config = load_models_and_config(
        region_info["rf_model"],
        region_info["xgb_model"],
        region_info["config"]
    )

    if not rf_model or not available_townships:
        st.warning(f"🚧 **{selected_region}** အတွက် Model သို့မဟုတ် Townships Data ပြင်ဆင်နေဆဲဖြစ်သည်။")
        st.stop()

    with st.spinner(f'{selected_township} အတွက် ဒေတာများ ဆွဲယူနေပါသည်...'):
        result_df = predict_uv_for_township(
            selected_township, 
            rf_model, 
            xgb_model, 
            config, 
            region_info["townships_csv"]
        )

    if result_df is not None:
        now_local = datetime.now()
        current_hour_floor = now_local.replace(minute=0, second=0, microsecond=0)
        
        matching_rows = result_df[result_df["Date & Time"] >= pd.Timestamp(current_hour_floor)]
        current_row = matching_rows.iloc[0] if not matching_rows.empty else result_df.iloc[0]
        
        current_uv = current_row["Predicted UV Index"]
        cat_text, uv_class = get_uv_category(current_uv)
        formatted_time_str = current_row["Date & Time"].strftime("%H:%M")

        st.markdown(f"Live UV index for **{selected_township}**, Myanmar — current level, hourly UV forecast, peak times, WHO sun protection advice.")

        col_left, col_right = st.columns([1, 1.4])

        with col_left:
            render_uv_gauge(uv_val=current_uv, time_str=formatted_time_str, location_str=selected_township)

        with col_right:
            st.markdown("#### Today's UV overview")
            today_date = current_row["Date & Time"].date()
            today_df = result_df[
                result_df["Date & Time"].dt.date == today_date
            ].copy()
            if today_df.empty:
                today_df = result_df.head(24).copy()

            # UV Index Level အလိုက် Hex Color သတ်မှတ်ပေးသည့် Helper Function
            def assign_uv_hex_color(uv_val):
                if uv_val <= 2.0:
                    return "#10b981"  # Low (Green)
                elif uv_val <= 5.0:
                    return "#f59e0b"  # Moderate (Yellow)
                elif uv_val <= 7.0:
                    return "#f97316"  # High (Orange)
                elif uv_val <= 10.0:
                    return "#ef4444"  # Very High (Red)
                else:
                    return "#a855f7"  # Extreme (Purple)

            # Hex Color Column ထည့်သွင်းခြင်း
            today_df["bar_color"] = today_df["Predicted UV Index"].apply(
                assign_uv_hex_color
            )

            # Bar Chart ဖန်တီးခြင်း
            fig_today = px.bar(
                today_df,
                x="Date & Time",
                y="Predicted UV Index",
                text="Predicted UV Index",
                color="bar_color",
                color_discrete_map="identity",
            )

            # Chart ပုံစံ ပြင်ဆင်ခြင်း
            fig_today.update_traces(
                texttemplate="%{text:.1f}",
                textposition="outside",
                marker=dict(
                    line=dict(color="rgba(255, 255, 255, 0.4)", width=1),
                    opacity=0.9,
                ),
            )

            # Transparent Backgrounds & Layout Styling
            fig_today.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Segoe UI, sans-serif"),
                height=330,
                margin=dict(l=10, r=10, t=25, b=10),
                xaxis=dict(showgrid=False, title=""),
                yaxis=dict(showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)", title=""),
                showlegend=False
            )

            # Chart ကို ၁ ကြိမ်သာ Render ပြုလုပ်မည်
            st.plotly_chart(fig_today, width="stretch")

        st.markdown("---")
        
        st.markdown(f"#### 📊 {selected_township} - လာမည့် (၇) ရက်စာ ခရမ်းလွန်ရောင်ခြည် ကျရောက်မှုအားခန့်မှန်းခြင်း")
        
        fig_trend = px.line(
            result_df,
            x="Date & Time",
            y="Predicted UV Index",
            markers=True
        )
        fig_trend.update_traces(
            line=dict(shape="spline", smoothing=1.3, color="#2ecc71", width=3),
            marker=dict(size=6, color="#f1c40f")
        )
        
        max_idx = result_df["Predicted UV Index"].idxmax()
        max_row = result_df.loc[max_idx]
        fig_trend.add_annotation(
            x=max_row["Date & Time"],
            y=max_row["Predicted UV Index"],
            text=f"Max: {max_row['Predicted UV Index']}",
            showarrow=True,
            arrowhead=2,
            font=dict(color="black", size=12),
            bgcolor="#f1c40f"
        )

        # Transparent Backgrounds -> Auto Theme Adaptive
        fig_trend.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Segoe UI, sans-serif"),
            height=380,
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(showgrid=False, gridcolor="rgba(128, 128, 128, 0.2)", title="ရက်စွဲ နှင့် အချိန်"),
            yaxis=dict(showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)", title="UV Index တန်ဖိုး"),
            hovermode="x unified"
        )
        st.plotly_chart(fig_trend, width="stretch")

        st.markdown(f"""
            <div class="guideline-box">
                <h4>Protection guidelines for {cat_text} (Current UV: {current_uv}):</h4>
                <ul>
                    <li>Seek shade during midday hours.</li>
                    <li>Wear a shirt, apply broad-spectrum sunscreen, and put on a hat.</li>
                    <li>Wear UV-blocking sunglasses.</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()