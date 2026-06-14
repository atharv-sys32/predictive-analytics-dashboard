import csv
import logging
import os
import sqlite3
import sys
import time
import uuid
from pathlib import Path

import joblib
import pandas as pd
from dotenv import load_dotenv

from preprocessing import engineer_single_row

load_dotenv(Path(__file__).parent.parent / '.env')

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s')
log = logging.getLogger(__name__)

BASE = Path(__file__).parent.parent
DB_PATH = BASE / 'data' / 'predictions.db'
CSV_PATH = BASE / 'data' / 'ecommerce_behavior.csv'
MODEL_PATH = BASE / 'models' / 'model.pkl'
PREPROCESSOR_PATH = BASE / 'models' / 'preprocessor.pkl'


def init_db(conn):
    conn.execute('''CREATE TABLE IF NOT EXISTS live_predictions (
        event_id TEXT PRIMARY KEY,
        event_time TEXT,
        user_id TEXT,
        user_session TEXT,
        category_code TEXT,
        brand TEXT,
        price REAL,
        event_type TEXT,
        prediction_probability REAL,
        predicted_class INTEGER,
        ingested_at TEXT
    )''')
    conn.commit()


def init_supabase():
    url = os.environ.get('SUPABASE_URL')
    key = os.environ.get('SUPABASE_KEY')
    if not url or not key or 'your-' in url:
        return None
    try:
        from supabase import create_client
        client = create_client(url, key)
        log.info(f"Supabase connected: {url}")
        return client
    except Exception as e:
        log.warning(f"Supabase unavailable, using local DB only: {e}")
        return None


def try_supabase_insert(payload, sb_client):
    if not sb_client:
        return
    try:
        sb_client.table('live_predictions').insert(payload).execute()
    except Exception as e:
        log.warning(f"Supabase insert failed: {e}")


def stream(batch_mode=False, max_rows=None):
    log.info("Loading model artifacts...")
    model = joblib.load(MODEL_PATH)
    mappings = joblib.load(PREPROCESSOR_PATH)

    conn = sqlite3.connect(str(DB_PATH))
    init_db(conn)

    sb_client = init_supabase()

    delay = 0.0 if batch_mode else 0.5
    session_states = {}
    count = 0

    log.info(f"Starting stream ({'batch' if batch_mode else 'live'} mode)...")
    with open(CSV_PATH, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if max_rows and count >= max_rows:
                break

            sid = row['user_session']
            if sid not in session_states:
                session_states[sid] = {'event_count': 0, 'cart_count': 0, 'prices': []}

            features = engineer_single_row(row, session_states[sid], mappings)
            prob = float(model.predict_proba(features)[0][1])
            pred_class = int(prob >= 0.5)

            payload = {
                'event_id': str(uuid.uuid4()),
                'event_time': row['event_time'],
                'user_id': row['user_id'],
                'user_session': sid,
                'category_code': row.get('category_code', 'unknown'),
                'brand': row.get('brand', 'unknown'),
                'price': float(row.get('price', 0) or 0),
                'event_type': row.get('event_type', 'view'),
                'prediction_probability': round(prob, 4),
                'predicted_class': pred_class,
                'ingested_at': pd.Timestamp.now().isoformat()
            }

            conn.execute(
                '''INSERT OR REPLACE INTO live_predictions VALUES
                (?,?,?,?,?,?,?,?,?,?,?)''',
                tuple(payload.values())
            )

            if count % 100 == 0:
                conn.commit()

            try_supabase_insert(payload, sb_client)

            count += 1
            if count % 500 == 0:
                log.info(f"Streamed {count:,} rows | Last prob: {prob:.3f}")

            if delay > 0:
                time.sleep(delay)

    conn.commit()
    conn.close()
    log.info(f"Streaming complete. {count:,} rows ingested.")


if __name__ == '__main__':
    batch = '--batch' in sys.argv
    max_r = None
    for arg in sys.argv:
        if arg.startswith('--max='):
            max_r = int(arg.split('=')[1])
    stream(batch_mode=batch, max_rows=max_r)
