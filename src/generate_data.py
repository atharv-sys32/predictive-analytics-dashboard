import numpy as np
import pandas as pd
from pathlib import Path

NUM_EVENTS = 550_000
NUM_USERS = 50_000

CATEGORIES = [
    'electronics.smartphone', 'electronics.laptop', 'electronics.tablet',
    'electronics.audio', 'appliances.kitchen', 'appliances.laundry',
    'furniture.living_room', 'furniture.bedroom', 'computers.components',
    'computers.peripherals', 'apparel.shoes', 'apparel.clothing',
    'sports.outdoor', 'sports.fitness', 'beauty.cosmetics'
]

BRANDS = [
    'samsung', 'apple', 'xiaomi', 'huawei', 'lg', 'sony', 'dell', 'hp',
    'nike', 'adidas', 'bosch', 'ikea', 'lenovo', 'asus', 'philips',
    'loreal', 'unknown'
]

PRICE_RANGES = {
    'electronics.smartphone': (150, 1200), 'electronics.laptop': (400, 2500),
    'electronics.tablet': (100, 800), 'electronics.audio': (20, 300),
    'appliances.kitchen': (30, 500), 'appliances.laundry': (200, 900),
    'furniture.living_room': (100, 2000), 'furniture.bedroom': (80, 1500),
    'computers.components': (20, 600), 'computers.peripherals': (10, 200),
    'apparel.shoes': (30, 250), 'apparel.clothing': (15, 200),
    'sports.outdoor': (20, 400), 'sports.fitness': (15, 300),
    'beauty.cosmetics': (5, 100)
}

CATEGORY_BASE_CONV = {
    'electronics.smartphone': 0.18, 'electronics.laptop': 0.10, 'electronics.tablet': 0.14,
    'electronics.audio': 0.22, 'appliances.kitchen': 0.25, 'appliances.laundry': 0.08,
    'furniture.living_room': 0.07, 'furniture.bedroom': 0.09, 'computers.components': 0.16,
    'computers.peripherals': 0.28, 'apparel.shoes': 0.30, 'apparel.clothing': 0.35,
    'sports.outdoor': 0.20, 'sports.fitness': 0.24, 'beauty.cosmetics': 0.38
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def generate_data():
    rng = np.random.default_rng(42)

    user_intent = rng.beta(2, 5, size=NUM_USERS)
    user_preferred_cat = rng.choice(CATEGORIES, size=NUM_USERS)
    user_preferred_brand = rng.choice(BRANDS, size=NUM_USERS)
    user_avg_depth = rng.gamma(2, 1.5, size=NUM_USERS).clip(1, 15)

    hour_weights = np.array([0.5, 0.3, 0.2, 0.2, 0.3, 0.5, 1.0, 2.0,
                             3.0, 4.0, 4.5, 5.0, 4.5, 4.0, 3.5, 3.0,
                             3.5, 4.0, 5.0, 6.0, 5.5, 4.0, 2.5, 1.0])
    hour_weights /= hour_weights.sum()

    all_events = []
    event_count = 0
    session_id = 0
    base_dates = pd.date_range('2024-01-01', periods=30, freq='D')

    while event_count < NUM_EVENTS:
        uid = rng.integers(0, NUM_USERS)
        intent = user_intent[uid]

        depth_base = user_avg_depth[uid]
        n_events = max(1, int(rng.normal(depth_base, depth_base * 0.4)))
        n_events = min(n_events, 20)

        cat = user_preferred_cat[uid] if rng.random() < 0.6 else rng.choice(CATEGORIES)
        brand = user_preferred_brand[uid] if rng.random() < 0.5 else rng.choice(BRANDS)
        hour = rng.choice(24, p=hour_weights)
        date = rng.choice(base_dates)
        price_lo, price_hi = PRICE_RANGES[cat]

        logit = (
            -1.5
            + 2.5 * intent
            + 0.8 * np.log1p(n_events) / np.log1p(10)
            + 0.4 * (1 if 18 <= hour <= 21 else 0)
            + 0.6 * CATEGORY_BASE_CONV[cat]
        )
        purchase_prob = sigmoid(logit)
        has_purchase = rng.random() < purchase_prob

        if has_purchase:
            n_carts = max(1, int(n_events * rng.uniform(0.25, 0.5)))
        else:
            n_carts = int(n_events * rng.uniform(0, 0.15)) if rng.random() < 0.2 else 0

        event_types = ['view'] * n_events
        if n_carts > 0 and n_events > 1:
            cart_positions = sorted(rng.choice(range(1, n_events), size=min(n_carts, n_events - 1), replace=False))
            for cp in cart_positions:
                event_types[cp] = 'cart'
        if has_purchase:
            event_types[-1] = 'purchase'

        if has_purchase:
            prices = rng.normal((price_lo + price_hi) * 0.4, (price_hi - price_lo) * 0.15, size=n_events).clip(price_lo, price_hi)
        else:
            prices = rng.uniform(price_lo, price_hi, size=n_events)
        prices = prices.round(2)

        base_time = pd.Timestamp(date) + pd.Timedelta(hours=int(hour))
        offsets = np.sort(rng.integers(0, 1800, size=n_events))
        times = [base_time + pd.Timedelta(seconds=int(s)) for s in offsets]
        product_ids = rng.integers(1000, 99999, size=n_events)

        for j in range(n_events):
            all_events.append({
                'event_time': times[j],
                'event_type': event_types[j],
                'product_id': int(product_ids[j]),
                'category_code': cat if rng.random() > 0.08 else rng.choice(CATEGORIES),
                'brand': brand if rng.random() > 0.1 else rng.choice(BRANDS),
                'price': prices[j],
                'user_id': f'user_{uid}',
                'user_session': f'sess_{session_id}'
            })
            event_count += 1
            if event_count >= NUM_EVENTS:
                break

        session_id += 1

    df = pd.DataFrame(all_events)
    df = df.sort_values('event_time').reset_index(drop=True)

    out_path = Path(__file__).parent.parent / 'data' / 'ecommerce_behavior.csv'
    df.to_csv(out_path, index=False)

    n_sessions = df['user_session'].nunique()
    purchase_sessions = df[df['event_type'] == 'purchase']['user_session'].nunique()
    print(f"Generated {len(df):,} events across {n_sessions:,} sessions")
    print(f"Purchase sessions: {purchase_sessions:,} ({purchase_sessions/n_sessions:.1%})")
    print(f"Saved to {out_path}")


if __name__ == '__main__':
    generate_data()
