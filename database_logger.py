import sqlite3
import pandas as pd
from pathlib import Path

# ==========================================
# DATABASE PATH CONFIGURATION
# ==========================================
# Database ဖိုင်သိမ်းဆည်းမည့် လမ်းကြောင်းကို သတ်မှတ်ခြင်း
DB_DIR = Path(r"D:\UV Index Prediction Project")
DB_DIR.mkdir(parents=True, exist_ok=True)  # အဆိုပါ Folder မရှိသေးပါက အလိုအလျောက် ဖန်တီးပေးမည်
DB_PATH = DB_DIR / "uv_database.db"

def init_db():
    """ Database နှင့် Table တည်ဆောက်ခြင်း """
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
    """ ခန့်မှန်းချက်များကို Database ထဲသို့ မှတ်တမ်းတင်ခြင်း """
    init_db()
    conn = sqlite3.connect(DB_PATH)
    
    # လိုအပ်မည့် data များကို ပေါင်းစပ်ခြင်း
    log_df = pd.DataFrame({
        'township': township,
        'forecast_time': result_df['Date & Time'].astype(str),
        'predicted_uv': result_df['Predicted UV Index'],
        'temperature': features_df.get('temperature_2m', 0.0),
        'cloud_cover': features_df.get('cloud_cover', 0.0)
    })
    
    log_df.to_sql('forecast_logs', conn, if_exists='append', index=False)
    conn.close()
    print(f"✅ {township} အတွက် ခန့်မှန်းချက် ဒေတာများကို Database သို့ အောင်မြင်စွာ မှတ်တမ်းတင်ပြီးပါပြီ။")

if __name__ == "__main__":
    # Test လုပ်ရန်အတွက်သာ
    print(f"Database will be saved at: {DB_PATH}")
    init_db()