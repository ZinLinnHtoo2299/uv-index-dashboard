import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from sklearn.metrics import mean_squared_error

BASE_DIR = Path(r"D:\UV Index Prediction Project\Yangon_Division_UV_index")
MODEL_DIR = BASE_DIR / "models"
MAIN_DATASET = BASE_DIR / "Yangon_Division_46_Townships_2021_2025_merged_dataset.csv"

def retrain_hybrid_model():
    print("[INFO] Starting automated model retraining process...")
    
    # 1. မူလ Dataset ကို ဖတ်ယူခြင်း (သို့မဟုတ် Database မှ Data အသစ်များနှင့် ပေါင်းခြင်း)
    if not MAIN_DATASET.exists():
        print(f"[ERROR] Main dataset not found at {MAIN_DATASET}")
        return
        
    df = pd.read_csv(MAIN_DATASET)
    
    with open(MODEL_DIR / "final_hybrid_config.json", "r") as f:
        config = json.load(f)
        
    feature_cols = config["feature_cols"]
    target_col = "uv_index" # သင့် Dataset ထဲရှိ Target ကော်လံနာမည်
    
    if target_col not in df.columns:
        print(f"[ERROR] Target column '{target_col}' not found in dataset.")
        return

    # Data ကို Train နှင့် Test ခွဲထုတ်ခြင်း
    X = df[feature_cols].fillna(0)
    y = df[target_col].fillna(0)
    
    train_size = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
    y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
    
    # Model ဟောင်း၏ Error (MSE) ကို တိုင်းတာခြင်းเพื่อ შედარება
    old_rf = joblib.load(MODEL_DIR / "final_rf_model.pkl")
    old_xgb = joblib.load(MODEL_DIR / "final_xgb_model.pkl")
    w_rf, w_xgb = config["weight_rf"], config["weight_xgb"]
    
    old_preds = (w_rf * old_rf.predict(X_test)) + (w_xgb * old_xgb.predict(X_test))
    old_rmse = np.sqrt(mean_squared_error(y_test, old_preds))
    print(f"[INFO] Current Model RMSE: {old_rmse:.4f}")
    
    # 2. Model အသစ်များ Train ခြင်း
    print("[INFO] Training new Random Forest & XGBoost models...")
    new_rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    new_rf.fit(X_train, y_train)
    
    new_xgb = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    new_xgb.fit(X_train, y_train)
    
    new_preds = (w_rf * new_rf.predict(X_test)) + (w_xgb * new_xgb.predict(X_test))
    new_rmse = np.sqrt(mean_squared_error(y_test, new_preds))
    print(f"[INFO] Newly Trained Model RMSE: {new_rmse:.4f}")
    
    # 3. Accuracy ပိုတက်လာမှသာ (RMSE နည်းမှသာ) Model အသစ်ဖြင့် အစားထိုးခြင်း
    if new_rmse < old_rmse:
        print("✅ Accuracy တက်လာသည်! Model အသစ်များကို သိမ်းဆည်းနေပါပြီ...")
        joblib.dump(new_rf, MODEL_DIR / "final_rf_model.pkl")
        joblib.dump(new_xgb, MODEL_DIR / "final_xgb_model.pkl")
        print("🎉 Model Retraining & Update Successful!")
    else:
        print("⚠️ Model အသစ်၏ Accuracy မှာ ယခင် Model လောက်မကောင်းမွန်ပါသဖြင့် Model အဟောင်းကိုသာ ဆက်လက်သုံးစွဲမည် ဖြစ်ပါသည်။")

if __name__ == "__main__":
    retrain_hybrid_model()