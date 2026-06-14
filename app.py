import json
import os
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / '.env')

BASE = Path(__file__).parent
DB_PATH = BASE / 'data' / 'predictions.db'
METRICS_PATH = BASE / 'models' / 'metrics.json'

st.set_page_config(
    page_title="E-Commerce Predictive Analytics",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
    .block-container {padding-top: 1rem;}
    div[data-testid="metric-container"] {
        background: #1e1e2e; border-radius: 8px; padding: 12px 16px; border: 1px solid #333;
    }
</style>
""", unsafe_allow_html=True)


def get_supabase_client():
    url = os.environ.get('SUPABASE_URL')
    key = os.environ.get('SUPABASE_KEY')
    if not url or not key:
        try:
            url = st.secrets['SUPABASE_URL']
            key = st.secrets['SUPABASE_KEY']
        except (KeyError, FileNotFoundError):
            return None
    if not url or not key or 'your-' in url:
        return None
    try:
        from supabase import create_client
        return create_client(url, key)
    except Exception:
        return None


@st.cache_data(ttl=5)
def load_data(limit=5000):
    sb = get_supabase_client()
    if sb:
        try:
            resp = sb.table('live_predictions').select('*').order(
                'ingested_at', desc=True
            ).limit(limit).execute()
            df = pd.DataFrame(resp.data)
            if not df.empty:
                df['event_time'] = pd.to_datetime(df['event_time'])
                df['ingested_at'] = pd.to_datetime(df['ingested_at'])
                df['price'] = pd.to_numeric(df['price'], errors='coerce').fillna(0)
                df['prediction_probability'] = pd.to_numeric(df['prediction_probability'], errors='coerce').fillna(0)
                df['predicted_class'] = pd.to_numeric(df['predicted_class'], errors='coerce').fillna(0).astype(int)
                return df
        except Exception as e:
            st.sidebar.warning(f"Supabase read failed, falling back to local DB: {e}")

    if not DB_PATH.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(str(DB_PATH))
    df = pd.read_sql(
        f"SELECT * FROM live_predictions ORDER BY ingested_at DESC LIMIT {limit}",
        conn
    )
    conn.close()
    if df.empty:
        return df
    df['event_time'] = pd.to_datetime(df['event_time'])
    df['ingested_at'] = pd.to_datetime(df['ingested_at'])
    df['price'] = pd.to_numeric(df['price'], errors='coerce').fillna(0)
    df['prediction_probability'] = pd.to_numeric(df['prediction_probability'], errors='coerce').fillna(0)
    return df


@st.cache_data(ttl=5)
def get_total_rows():
    sb = get_supabase_client()
    if sb:
        try:
            resp = sb.table('live_predictions').select('event_id', count='exact').limit(1).execute()
            return resp.count
        except Exception:
            pass
    if not DB_PATH.exists():
        return 0
    conn = sqlite3.connect(str(DB_PATH))
    total = conn.execute("SELECT COUNT(*) FROM live_predictions").fetchone()[0]
    conn.close()
    return total


def load_metrics():
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH) as f:
        return json.load(f)


def render_kpi_row(df):
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Events", f"{len(df):,}")
    c2.metric("Active Sessions", f"{df['user_session'].nunique():,}")
    purchases = df[df['predicted_class'] == 1]
    c3.metric("Predicted Purchases", f"{len(purchases):,}")
    churns = df[df['predicted_class'] == 0]
    c4.metric("Predicted Churns", f"{len(churns):,}")
    c5.metric("Avg Purchase Prob", f"{df['prediction_probability'].mean():.2%}")


def render_live_overview(df):
    st.subheader("Live Overview")
    render_kpi_row(df)
    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        ts = df.set_index('event_time').sort_index()
        rolling = ts['prediction_probability'].rolling('5min').mean().dropna()
        if not rolling.empty:
            fig = px.line(
                x=rolling.index, y=rolling.values,
                title="Rolling Avg Purchase Probability (5-min window)",
                labels={'x': 'Time', 'y': 'Probability'}
            )
            fig.update_layout(height=350, margin=dict(t=40, b=20))
            st.plotly_chart(fig, width="stretch")

    with col2:
        fig = px.histogram(
            df, x='prediction_probability', nbins=40,
            title="Prediction Score Distribution",
            labels={'prediction_probability': 'Purchase Probability', 'count': 'Count'},
            color_discrete_sequence=['#636EFA']
        )
        fig.update_layout(height=350, margin=dict(t=40, b=20))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Recent Predictions Feed")
    recent = df.head(15)[['event_time', 'user_id', 'category_code', 'brand', 'price',
                           'event_type', 'prediction_probability', 'predicted_class']].copy()
    recent['Status'] = recent['predicted_class'].map({1: '🟢 Purchase', 0: '🔴 Churn'})
    recent['prediction_probability'] = recent['prediction_probability'].map('{:.2%}'.format)
    st.dataframe(recent.drop(columns=['predicted_class']), width="stretch", hide_index=True)


def render_user_analytics(df):
    st.subheader("User Behavioral Analytics")

    col1, col2, col3 = st.columns(3)

    with col1:
        hourly = df.groupby(df['event_time'].dt.hour).agg(
            conversion_rate=('predicted_class', 'mean'),
            count=('event_id', 'count')
        ).reset_index()
        hourly.columns = ['Hour', 'Conversion Rate', 'Count']
        fig = px.bar(
            hourly, x='Hour', y='Conversion Rate',
            title="Conversion Rate by Hour of Day",
            color='Conversion Rate', color_continuous_scale='RdYlGn'
        )
        fig.update_layout(height=350, margin=dict(t=40, b=20))
        st.plotly_chart(fig, width="stretch")

    with col2:
        dow_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        daily = df.groupby(df['event_time'].dt.dayofweek)['predicted_class'].mean().reset_index()
        daily.columns = ['Day', 'Conversion Rate']
        daily['Day'] = daily['Day'].map(lambda x: dow_names[int(x)])
        fig = px.bar(
            daily, x='Day', y='Conversion Rate',
            title="Conversion Rate by Day of Week",
            color='Conversion Rate', color_continuous_scale='RdYlGn'
        )
        fig.update_layout(height=350, margin=dict(t=40, b=20))
        st.plotly_chart(fig, width="stretch")

    with col3:
        hourly_vol = df.groupby(df['event_time'].dt.hour)['event_id'].count().reset_index()
        hourly_vol.columns = ['Hour', 'Sessions']
        fig = px.area(
            hourly_vol, x='Hour', y='Sessions',
            title="Traffic Volume by Hour",
            color_discrete_sequence=['#AB63FA']
        )
        fig.update_layout(height=350, margin=dict(t=40, b=20))
        st.plotly_chart(fig, width="stretch")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        top_cats = df['category_code'].value_counts().head(10).reset_index()
        top_cats.columns = ['Category', 'Events']
        fig = px.bar(
            top_cats, x='Events', y='Category', orientation='h',
            title="Top 10 Categories by Event Volume",
            color='Events', color_continuous_scale='Viridis'
        )
        fig.update_layout(height=400, margin=dict(t=40, b=20), yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, width="stretch")

    with col2:
        top_brands = df['brand'].value_counts().head(10).reset_index()
        top_brands.columns = ['Brand', 'Events']
        fig = px.bar(
            top_brands, x='Events', y='Brand', orientation='h',
            title="Top 10 Brands by Event Volume",
            color='Events', color_continuous_scale='Plasma'
        )
        fig.update_layout(height=400, margin=dict(t=40, b=20), yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, width="stretch")

    col1, col2 = st.columns(2)

    with col1:
        evt_dist = df['event_type'].value_counts().reset_index()
        evt_dist.columns = ['Event Type', 'Count']
        fig = px.pie(
            evt_dist, values='Count', names='Event Type',
            title="Event Type Distribution",
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig.update_layout(height=350, margin=dict(t=40, b=20))
        st.plotly_chart(fig, width="stretch")

    with col2:
        cat_conv = df.groupby('category_code')['predicted_class'].mean().sort_values(ascending=False).head(10).reset_index()
        cat_conv.columns = ['Category', 'Conversion Rate']
        fig = px.bar(
            cat_conv, x='Conversion Rate', y='Category', orientation='h',
            title="Top Categories by Conversion Rate",
            color='Conversion Rate', color_continuous_scale='RdYlGn'
        )
        fig.update_layout(height=350, margin=dict(t=40, b=20), yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, width="stretch")


def render_revenue_insights(df):
    st.subheader("Revenue Insights")

    predicted_revenue = df[df['predicted_class'] == 1]['price'].sum()
    avg_order = df[df['predicted_class'] == 1]['price'].mean() if len(df[df['predicted_class'] == 1]) > 0 else 0
    at_risk = df[df['predicted_class'] == 0]['price'].sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted Revenue", f"${predicted_revenue:,.0f}")
    c2.metric("Avg Predicted Order Value", f"${avg_order:,.2f}")
    c3.metric("Revenue at Risk (Churns)", f"${at_risk:,.0f}")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(
            df, x='price', nbins=50,
            title="Price Distribution Across Events",
            labels={'price': 'Price ($)', 'count': 'Count'},
            color_discrete_sequence=['#19D3F3']
        )
        fig.update_layout(height=350, margin=dict(t=40, b=20))
        st.plotly_chart(fig, width="stretch")

    with col2:
        rev_df = df.copy()
        rev_df['predicted_revenue'] = rev_df['price'] * rev_df['predicted_class']
        rev_by_cat = rev_df.groupby('category_code')['predicted_revenue'].sum().sort_values(
            ascending=False
        ).head(10).reset_index()
        rev_by_cat.columns = ['Category', 'Predicted Revenue']
        fig = px.bar(
            rev_by_cat, x='Predicted Revenue', y='Category', orientation='h',
            title="Predicted Revenue by Category",
            color='Predicted Revenue', color_continuous_scale='Mint'
        )
        fig.update_layout(height=350, margin=dict(t=40, b=20), yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, width="stretch")

    fig = px.scatter(
        df.sample(min(2000, len(df))), x='price', y='prediction_probability',
        color='predicted_class', title="Price vs Purchase Probability",
        labels={'price': 'Price ($)', 'prediction_probability': 'Purchase Probability'},
        color_discrete_map={0: '#EF553B', 1: '#00CC96'},
        opacity=0.5
    )
    fig.update_layout(height=400, margin=dict(t=40, b=20))
    st.plotly_chart(fig, width="stretch")


def render_model_performance(metrics):
    st.subheader("Model Performance")

    if not metrics:
        st.warning("No model metrics found. Train the model first.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AUC-ROC", f"{metrics['auc_roc']:.4f}")
    c2.metric("F1-Score", f"{metrics['f1_score']:.4f}")
    c3.metric("Precision", f"{metrics['precision']:.4f}")
    c4.metric("Recall", f"{metrics['recall']:.4f}")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        roc = metrics.get('roc_curve', {})
        if roc:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=roc['fpr'], y=roc['tpr'], mode='lines', name=f"Model (AUC={metrics['auc_roc']:.3f})"))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random', line=dict(dash='dash', color='gray')))
            fig.update_layout(
                title="ROC Curve", xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate", height=400, margin=dict(t=40, b=20)
            )
            st.plotly_chart(fig, width="stretch")

    with col2:
        cm = metrics.get('confusion_matrix')
        if cm:
            fig = go.Figure(data=go.Heatmap(
                z=cm, x=['Predicted Churn', 'Predicted Purchase'],
                y=['Actual Churn', 'Actual Purchase'],
                colorscale='Blues', text=cm, texttemplate='%{text:,}',
                showscale=False
            ))
            fig.update_layout(
                title="Confusion Matrix", height=400, margin=dict(t=40, b=20)
            )
            st.plotly_chart(fig, width="stretch")

    importance = metrics.get('feature_importance', {})
    if importance:
        imp_df = pd.DataFrame(
            sorted(importance.items(), key=lambda x: x[1], reverse=True),
            columns=['Feature', 'Importance']
        )
        fig = px.bar(
            imp_df, x='Importance', y='Feature', orientation='h',
            title="Feature Importance (XGBoost)",
            color='Importance', color_continuous_scale='Oranges'
        )
        fig.update_layout(height=400, margin=dict(t=40, b=20), yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, width="stretch")

    st.caption(
        f"Trained on {metrics.get('train_samples', 'N/A'):,} samples | "
        f"Tested on {metrics.get('test_samples', 'N/A'):,} samples | "
        f"Positive rate: {metrics.get('positive_rate', 0):.2%}"
    )


def main():
    st.title("📊 E-Commerce Predictive Analytics Dashboard")

    with st.sidebar:
        st.header("Controls")
        auto_refresh = st.toggle("Auto-Refresh (5s)", value=True)
        if st.button("🔄 Refresh Now"):
            st.cache_data.clear()
        st.divider()
        row_limit = st.slider("Data Window", 500, 10000, 5000, 500)
        st.divider()

        total = get_total_rows()
        if total > 0:
            st.metric("Total Rows in DB", f"{total:,}")
            sb = get_supabase_client()
            st.caption(f"Source: {'Supabase' if sb else 'Local SQLite'}")
        else:
            st.warning("No data yet. Run the streamer first.")

    df = load_data(row_limit)

    if df.empty:
        st.warning("No prediction data available. Start the streamer to populate data.")
        st.code("cd src && python streamer.py --batch --max=5000", language="bash")
        return

    tab1, tab2, tab3, tab4 = st.tabs([
        "🔴 Live Overview", "👥 User Analytics",
        "💰 Revenue Insights", "🤖 Model Performance"
    ])

    with tab1:
        render_live_overview(df)
    with tab2:
        render_user_analytics(df)
    with tab3:
        render_revenue_insights(df)
    with tab4:
        render_model_performance(load_metrics())

    if auto_refresh:
        import time
        time.sleep(5)
        st.rerun()


if __name__ == '__main__':
    main()
