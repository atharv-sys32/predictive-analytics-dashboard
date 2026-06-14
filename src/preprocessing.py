import pandas as pd
import numpy as np


FEATURE_COLUMNS = [
    'hour', 'day_of_week', 'price', 'session_event_count',
    'session_cart_count', 'session_view_count', 'session_avg_price',
    'category_encoded', 'brand_encoded', 'is_cart_event',
    'price_rank_in_session', 'session_price_std', 'session_cart_ratio',
    'price_log', 'hour_sin', 'hour_cos'
]


def build_label_mappings(df):
    cat_freq = df['category_code'].value_counts()
    cat_map = {cat: i for i, cat in enumerate(cat_freq.index)}

    brand_freq = df['brand'].value_counts()
    brand_map = {brand: i for i, brand in enumerate(brand_freq.index)}

    return {'category_map': cat_map, 'brand_map': brand_map}


def engineer_features(df, mappings):
    df = df.copy()
    df['event_time'] = pd.to_datetime(df['event_time'])
    df['hour'] = df['event_time'].dt.hour
    df['day_of_week'] = df['event_time'].dt.dayofweek
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    df['category_code'] = df['category_code'].fillna('unknown')
    df['brand'] = df['brand'].fillna('unknown')
    df['price'] = df['price'].fillna(df['price'].median())
    df['price_log'] = np.log1p(df['price'])

    df['category_encoded'] = df['category_code'].map(mappings['category_map']).fillna(-1).astype(int)
    df['brand_encoded'] = df['brand'].map(mappings['brand_map']).fillna(-1).astype(int)
    df['is_cart_event'] = (df['event_type'] == 'cart').astype(int)

    df['session_event_count'] = df.groupby('user_session').cumcount() + 1
    df['session_cart_count'] = df.groupby('user_session')['is_cart_event'].cumsum()
    df['session_view_count'] = df['session_event_count'] - df['session_cart_count']
    df['session_avg_price'] = df.groupby('user_session')['price'].expanding().mean().droplevel(0)
    df['session_price_std'] = df.groupby('user_session')['price'].expanding().std().droplevel(0).fillna(0)
    df['price_rank_in_session'] = df.groupby('user_session')['price'].rank(method='min')
    df['session_cart_ratio'] = df['session_cart_count'] / df['session_event_count']

    return df[FEATURE_COLUMNS]


def engineer_single_row(row_dict, session_state, mappings):
    hour = pd.Timestamp(row_dict['event_time']).hour
    dow = pd.Timestamp(row_dict['event_time']).dayofweek
    price = float(row_dict.get('price', 0) or 0)
    category = str(row_dict.get('category_code', 'unknown') or 'unknown')
    brand = str(row_dict.get('brand', 'unknown') or 'unknown')
    event_type = row_dict.get('event_type', 'view')

    is_cart = 1 if event_type == 'cart' else 0
    session_state['event_count'] += 1
    session_state['cart_count'] += is_cart
    session_state['prices'].append(price)

    prices_arr = session_state['prices']
    avg_price = np.mean(prices_arr)
    price_std = np.std(prices_arr) if len(prices_arr) > 1 else 0.0
    price_rank = sorted(prices_arr).index(price) + 1

    features = {
        'hour': hour,
        'day_of_week': dow,
        'price': price,
        'session_event_count': session_state['event_count'],
        'session_cart_count': session_state['cart_count'],
        'session_view_count': session_state['event_count'] - session_state['cart_count'],
        'session_avg_price': avg_price,
        'category_encoded': mappings['category_map'].get(category, -1),
        'brand_encoded': mappings['brand_map'].get(brand, -1),
        'is_cart_event': is_cart,
        'price_rank_in_session': price_rank,
        'session_price_std': price_std,
        'session_cart_ratio': session_state['cart_count'] / session_state['event_count'],
        'price_log': np.log1p(price),
        'hour_sin': np.sin(2 * np.pi * hour / 24),
        'hour_cos': np.cos(2 * np.pi * hour / 24),
    }

    return pd.DataFrame([features])[FEATURE_COLUMNS]
