# E-Commerce Predictive Analytics Dashboard

A complete Data Engineering and Machine Learning pipeline that simulates real-time e-commerce traffic, predicts user behavior (conversion vs. churn) using XGBoost, and visualizes live metrics.

## Architecture

1. **Data Simulator**: Generates realistic user browsing sessions (views, carts, purchases) with varying user intent and temporal patterns.
2. **Inference Engine**: Feature engineers raw data in real-time and scores it against an XGBoost classifier (AUC-ROC 0.92).
3. **ETL Streamer**: Ingests the scored data and pushes it concurrently to a local SQLite database and a cloud PostgreSQL database (Supabase).
4. **Live Dashboard**: A Streamlit frontend that polls the database every 5 seconds to provide real-time updates across 20+ analytical panels.

## Tech Stack
- **Python** (Data Generation & Backend)
- **Scikit-Learn & XGBoost** (Machine Learning)
- **Pandas & NumPy** (Feature Engineering)
- **PostgreSQL / Supabase** (Cloud Data Warehouse)
- **Streamlit & Plotly** (Dashboarding)

---

## Getting Started (Local Development)

### 1. Installation
Ensure you have Python 3.9+ installed.

```bash
# Clone the repository
git clone https://github.com/yourusername/predictive-analytics-dashboard.git
cd predictive-analytics-dashboard

# Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Data & Train Model
```bash
# Generates 550,000 synthetic e-commerce records (data/ecommerce_behavior.csv)
python src/generate_data.py

# Trains the XGBoost model and saves artifacts to /models
python src/train_model.py
```

### 3. Run the Streamer
The streamer acts as the ETL bridge. By default, it writes to a local SQLite database (`data/predictions.db`).

```bash
# Stream 5,000 rows as a batch to populate the dashboard immediately
python src/streamer.py --batch --max=5000

# Or simulate real-time traffic (0.5s delay per row)
# python src/streamer.py
```

### 4. Launch the Dashboard
```bash
streamlit run app.py
```

---

## Cloud Deployment (Supabase & Streamlit Cloud)

To make the dashboard publicly accessible and read from a cloud database, follow these steps:

### Phase 1: Set up Supabase (Free Database)
1. Go to [supabase.com](https://supabase.com) and create a new project.
2. Once the project is provisioned, go to the **SQL Editor**.
3. Copy the contents of `setup_supabase.sql` from this repository, paste it into the SQL Editor, and click **Run**.
4. Go to **Project Settings > API**.
5. Copy your **Project URL** and **anon public key**.

### Phase 2: Populate Cloud Database
In your local project directory, create a `.env` file:
```env
SUPABASE_URL=https://your-project-id.supabase.co
SUPABASE_KEY=your-anon-public-key
```

Run the streamer locally again to push data to the cloud:
```bash
python src/streamer.py --batch --max=10000
```
*Note: Because the `.env` variables are present, the streamer will now push data to **both** SQLite and Supabase simultaneously.*

### Phase 3: Deploy Streamlit App
1. Push your code to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and log in with GitHub.
3. Click **New app** and select your repository. Set `app.py` as the Main file path.
4. Click **Advanced settings > Secrets** and paste your Supabase credentials:
   ```toml
   SUPABASE_URL = "https://your-project-id.supabase.co"
   SUPABASE_KEY = "your-anon-public-key"
   ```
5. Click **Deploy**.

---

## Operating the Deployed App

Once deployed, the Streamlit dashboard reads exclusively from Supabase. It will show whatever data is currently in the cloud database.

**Simulating "Live" Traffic in Production:**
To make the deployed dashboard look like it's receiving live traffic (e.g., during a demo or an interview):
1. Keep the deployed dashboard open in your browser.
2. On your local machine, open your terminal and run the streamer without the batch flag:
   ```bash
   python src/streamer.py
   ```
3. This sends rows to Supabase one by one with a 0.5-second delay.
4. The cloud dashboard will auto-refresh every 5 seconds, picking up the new rows exactly as they arrive, proving the real-time nature of the pipeline.
