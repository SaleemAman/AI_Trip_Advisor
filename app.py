"""
AI Trip Advisor — Final Version
Riphah International University | AI Semester Project 2026
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import requests
import random
import time
import re
import os
import tempfile
from fpdf import FPDF
from datetime import date, timedelta, datetime
import streamlit.components.v1 as components
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

st.set_page_config(
    page_title="AI Trip Advisor 🇵🇰",
    page_icon="✈️",
    layout="wide",          # ← KEEP wide so chat box has enough space (fixes horizontal error)
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg:      #131314;
    --surface: #1E1F20;
    --card:    #282A2C;
    --border:  rgba(255,255,255,0.1);
    --text:    #E3E3E3;
    --muted:   #C4C7C5;
    --primary: #A8C7FA;
}

html, body, .stApp {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 16px !important;
}

/* ── FIX: Give the main content enough room so the chat input never overflows ── */
/* This was causing "Not enough horizontal space to render a single character"  */
.block-container {
    padding: 2rem 2rem 8rem 2rem !important;
    max-width: 820px !important;
    margin: 0 auto !important;
    min-width: 0 !important;   /* ← key fix: allows flex children to shrink */
}

footer { visibility: hidden; }

p, div, span, li { font-size: 1rem !important; line-height: 1.6 !important; }
h1 {
    font-family: 'Inter', sans-serif;
    font-size: clamp(2rem, 5vw, 3.2rem) !important;
    margin-bottom: 0.5rem !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    letter-spacing: -1px;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #1E1F20 !important;
    border-right: 1px solid var(--border);
}
.memory-btn > button {
    background: var(--bg) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    color: var(--text) !important;
    padding: 14px 16px !important;
    font-size: 0.95rem !important;
    justify-content: flex-start !important;
    text-align: left !important;
    margin-bottom: 10px !important;
    transition: all 0.2s !important;
    width: 100% !important;
    white-space: normal !important;
    line-height: 1.4 !important;
}
.memory-btn > button:hover {
    border-color: var(--primary) !important;
    background: rgba(168,199,250,0.08) !important;
}

/* ── Suggestion Cards (2×2 grid) ── */
.sugg-card > button {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    color: var(--text) !important;
    padding: 18px 16px !important;
    height: auto !important;
    min-height: 80px !important;
    display: flex !important;
    justify-content: flex-start !important;
    align-items: flex-start !important;
    text-align: left !important;
    transition: all 0.2s !important;
    white-space: normal !important;
    width: 100% !important;
    line-height: 1.4 !important;
}
.sugg-card > button:hover {
    background: var(--card) !important;
    border-color: var(--primary) !important;
}

/* ── Chat bubble animations ── */
@keyframes popInRight {
    0%   { opacity: 0; transform: scale(0.95) translateX(20px); }
    100% { opacity: 1; transform: scale(1)    translateX(0);     }
}
@keyframes popInLeft {
    0%   { opacity: 0; transform: scale(0.95) translateX(-20px); }
    100% { opacity: 1; transform: scale(1)    translateX(0);      }
}

.chat-user {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 1.2rem;
    animation: popInRight 0.3s cubic-bezier(0.175,0.885,0.32,1.275) forwards;
}
.chat-user-bubble {
    background-color: #383A3D;
    padding: 12px 18px;
    border-radius: 20px 20px 4px 20px;
    max-width: 75%;
    color: #E3E3E3;
    font-size: 1rem !important;
    word-break: break-word;
}
.chat-bot {
    display: flex;
    justify-content: flex-start;
    margin-bottom: 1.2rem;
    animation: popInLeft 0.3s cubic-bezier(0.175,0.885,0.32,1.275) forwards;
}
.chat-bot-bubble {
    background-color: #1E1F20;
    border: 1px solid rgba(255,255,255,0.1);
    padding: 14px 18px;
    border-radius: 20px 20px 20px 4px;
    max-width: 85%;
    color: #E3E3E3;
    font-size: 1rem !important;
    word-break: break-word;
}

/* ── Hide Streamlit native chat avatar ── */
[data-testid="stChatMessageAvatar"] { display: none !important; }

/* ── Chat input: scale up send button ── */
[data-testid="stChatInputSubmitButton"] {
    transform: scale(1.2);
    right: 48px !important;    /* leave space for mic icon next to it */
    bottom: 8px !important;
}

/* ── Result cards ── */
.result-hero {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 24px;
    margin: 16px 0;
    border-top: 4px solid var(--primary);
    word-break: break-word;
}
.day-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    margin: 14px 0;
    overflow: hidden;
    word-break: break-word;
}
.day-header {
    background: #303336;
    padding: 14px 18px;
    font-weight: 600;
    color: #FFF;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 1rem !important;
}
.act-row {
    display: flex;
    gap: 14px;
    margin-bottom: 14px;
    align-items: flex-start;
    padding: 0 18px;
}
.act-icon {
    font-size: 1.3rem;
    background: var(--bg);
    padding: 7px;
    border-radius: 10px;
    border: 1px solid var(--border);
    flex-shrink: 0;
}
.act-title {
    font-weight: 700;
    color: var(--primary);
    text-transform: uppercase;
    font-size: 0.75rem !important;
    letter-spacing: 1px;
    margin-bottom: 3px;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--border) !important;
}
.stTabs [data-baseweb="tab"] {
    color: var(--muted) !important;
    font-size: 0.9rem !important;
    padding: 10px 16px !important;
}
.stTabs [aria-selected="true"] {
    color: var(--primary) !important;
    border-bottom: 2px solid var(--primary) !important;
}

/* ── PDF button ── */
.pdf-btn > button {
    background: var(--surface) !important;
    border: 1px solid var(--primary) !important;
    border-radius: 12px !important;
    color: var(--primary) !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: 12px !important;
    transition: all 0.2s !important;
    width: 100% !important;
}
.pdf-btn > button:hover {
    background: rgba(168,199,250,0.1) !important;
}

/* ── Prevent horizontal overflow everywhere ── */
* { box-sizing: border-box; }
img, table, pre, code { max-width: 100%; overflow-x: auto; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATA & CLASSIFIER
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("pakistan.csv")
    df = df[df['type'] == 'CITY']
    df = df.dropna(subset=['city', 'region', 'latitude', 'longitude'])
    df = df[df['population'] > 0]
    return df

df = load_data()

@st.cache_resource
def train_clf(df):
    def label(r):
        if r in ["Gilgit-Baltistan", "Azad Kashmir", "Khyber Pakhtunkhwa"]:
            return "Adventure"
        elif r in ["Punjab", "Sindh"]:
            return "History & Culture"
        elif r == "Balochistan":
            return "Coastal & Nature"
        return "City Life"
    d = df.copy()
    d['lbl'] = d['region'].apply(label)
    le = LabelEncoder()
    d['le'] = le.fit_transform(d['lbl'])
    X = d[['latitude', 'longitude', 'population']].values
    y = d['le'].values
    Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.25, random_state=42)
    m = RandomForestClassifier(n_estimators=100, random_state=42)
    m.fit(Xt, yt)
    return m, le, round(accuracy_score(yv, m.predict(Xv)) * 100, 1)

clf, clf_enc, clf_acc = train_clf(df)


# ─────────────────────────────────────────────
# SUGGESTIONS
# ─────────────────────────────────────────────
ALL_SUGG = [
    ("🏔️", "A trip to northern Pakistan",  "Hunza, Skardu & Gilgit"),
    ("🏛️", "Historical places in Lahore",   "Forts & Mughal heritage"),
    ("🏖️", "A coastal trip to Karachi",     "Beaches & seafood"),
    ("🌿", "A trek in Swat Valley",         "Nature & adventure"),
    ("❄️", "Winter trip to Nathia Gali",    "Family of 4, cozy & scenic"),
    ("🌊", "Gwadar coastal highway",        "Balochistan's hidden coast"),
]

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
for k, v in {
    'messages':      [],
    'trip_draft':    {},
    'awaiting_days': False,
    'is_loading':    False,
    'suggestions':   random.sample(ALL_SUGG, 4),
    'show_pdf':      {},      # keyed by message index → bool
}.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ─────────────────────────────────────────────
# SIDEBAR — Trip History
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="font-size:1.3rem;font-weight:600;color:#FFF;margin-bottom:20px;padding-top:8px;">
        ✈️ Trip History
    </div>
    """, unsafe_allow_html=True)

    history = [m for m in st.session_state.messages if m.get("type") == "trip_result"]
    if not history:
        st.markdown("<div style='color:#9AA0A6;font-size:0.9rem;'>Your generated trips will appear here.</div>",
                    unsafe_allow_html=True)
    else:
        for i, msg in enumerate(reversed(history)):
            d = msg["data"]
            st.markdown('<div class="memory-btn">', unsafe_allow_html=True)
            st.button(
                f"📍 {d['city']}\n{d['days']} Days · {d['date'].strftime('%b %d, %Y')}",
                key=f"hist_{i}", use_container_width=True
            )
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    if st.button("🗑️  Clear History", use_container_width=True):
        st.session_state.messages     = []
        st.session_state.trip_draft   = {}
        st.session_state.awaiting_days = False
        st.session_state.show_pdf     = {}
        st.rerun()



# ─────────────────────────────────────────────
# NLP & HELPERS
# ─────────────────────────────────────────────
def gmaps_coord(lat, lon):
    return f"https://www.google.com/maps?q={lat},{lon}"


def gmaps_search(city, region):
    return f"https://www.google.com/maps/search/{city.replace(' ', '+')}+{region.replace(' ', '+')}+Pakistan"


def is_greeting(text):
    greetings = ["hi", "hello", "hey", "how are you", "what's up", "good morning", "good evening", "greetings"]
    cleaned = text.lower().strip()
    return any(cleaned.startswith(g) for g in greetings) and len(cleaned.split()) < 7


def find_all_dates(text):
    """Extracts all recognizable dates from the text to calculate date ranges."""
    t = text.lower()
    month_map = {
        'january': 1, 'february': 2, 'march': 3, 'april': 4, 'may': 5, 'june': 6,
        'july': 7, 'august': 8, 'september': 9, 'october': 10, 'november': 11, 'december': 12,
        'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'jun': 6, 'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12
    }
    found_dates = []
    yr = date.today().year

    # Matches "15 may 2026", "15th May", "May 15"
    pattern = r'(?:(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+)(?:\s+(\d{4}))?)|(?:([a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?(?:\s+(\d{4}))?)'
    for m in re.finditer(pattern, t):
        day_str = m.group(1) or m.group(5)
        month_str = m.group(2) or m.group(4)
        year_str = m.group(3) or m.group(6)

        if month_str in month_map:
            try:
                y = int(year_str) if year_str else yr
                d = date(y, month_map[month_str], int(day_str))
                # If date passed this year, roll to next year
                if not year_str and d < date.today() and (date.today() - d).days > 30:
                    d = date(yr + 1, month_map[month_str], int(day_str))
                found_dates.append(d)
            except:
                pass

    # Check standard ISO/Slash formats (YYYY-MM-DD or DD/MM/YYYY)
    for pat in [r'(\d{4})[/-](\d{1,2})[/-](\d{1,2})', r'(\d{1,2})[/-](\d{1,2})[/-](\d{4})']:
        for m in re.finditer(pat, t):
            g = m.groups()
            try:
                if len(g[0]) == 4:
                    d = date(int(g[0]), int(g[1]), int(g[2]))
                else:
                    d = date(int(g[2]), int(g[1]), int(g[0]))
                found_dates.append(d)
            except:
                pass

    return sorted(list(set(found_dates)))  # Return unique, chronologically sorted dates


def extract_days(text):
    # 1. Look for explicit days (e.g., "5 days")
    for pat in [r'(\d+)\s*(?:days?|nights?)', r'for\s+(\d+)\s*day', r'(\d+)-day']:
        m = re.search(pat, text.lower())
        if m: return int(m.group(1))

    # 2. Standalone number
    if text.strip().isdigit():
        return int(text.strip())

    # 3. Number words
    words_to_num = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9,
                    'ten': 10}
    for w, n in words_to_num.items():
        if w in text.lower().split(): return n

    # 4. Date range math (e.g., "From 15 May to 19 May")
    dates = find_all_dates(text)
    if len(dates) >= 2:
        diff = (dates[-1] - dates[0]).days
        if diff >= 0:
            return diff + 1  # Include both start and end days
    elif len(dates) == 1:
        # If they only provide one specific date (e.g., "for the 14th"), assume it's a 1-day trip
        if "from" not in text.lower() and "between" not in text.lower():
            return 1

    return None


def analyze(text):
    t = text.lower()
    out = {}
    kw = {
        "Mountains & Adventure": ["mountain", "trek", "hike", "adventure", "peak", "snow", "k2", "nanga", "gilgit",
                                  "skardu", "hunza", "glacier", "northern", "north", "camping", "swat", "chitral",
                                  "fairy meadows", "naran", "kaghan"],
        "History & Culture": ["history", "historical", "culture", "museum", "ancient", "heritage", "fort", "mosque",
                              "lahore", "architecture", "ruins", "monument", "mughal", "mohenjo", "taxila", "old",
                              "peshawar", "bahawalpur", "multan"],
        "Coastal & Beach": ["beach", "sea", "coast", "coastal", "ocean", "water", "gwadar", "fishing", "island",
                            "karachi", "surf", "waves", "port", "makran", "ormara"],
        "City Life": ["city", "urban", "shopping", "food", "restaurant", "mall", "market", "bazaar", "modern", "cafe",
                      "islamabad", "rawalpindi", "foodie", "street food", "faisalabad"],
    }
    sc = {m: sum(1 for w in ws if w in t) for m, ws in kw.items()}
    best = max(sc, key=sc.get)
    out['mood'] = best if sc[best] > 0 else 'City Life'

    extracted_days = extract_days(t)
    if extracted_days: out['days'] = min(extracted_days, 30)

    for pat in [r'(\d+)\s*(?:people|persons?|travelers?|members?|of us|friends?)', r'(?:family|group)\s+of\s+(\d+)']:
        m = re.search(pat, t)
        if m: out['travelers'] = min(int(m.group(1)), 20); break
    if 'travelers' not in out:
        if 'family' in t:
            out['travelers'] = 4
        elif any(w in t for w in ['couple', 'wife', 'husband']):
            out['travelers'] = 2
        elif any(w in t for w in ['solo', 'alone', 'myself']):
            out['travelers'] = 1

    if any(w in t for w in ['luxury', '5 star', 'premium']):
        out['budget'] = "Luxury (Rs. 15,000+/day)"
    elif any(w in t for w in ['medium', 'mid', 'moderate', 'average']):
        out['budget'] = "Mid-Range (Rs. 5,000–15,000/day)"
    elif any(w in t for w in ['budget', 'cheap', 'low', 'affordable']):
        out['budget'] = "Budget (Under Rs. 5,000/day)"

    cities = ['lahore', 'karachi', 'islamabad', 'rawalpindi', 'peshawar', 'quetta', 'multan', 'faisalabad',
              'sialkot', 'gwadar', 'hunza', 'skardu', 'gilgit', 'murree', 'swat', 'chitral', 'abbottabad',
              'nathiagali', 'naran', 'kaghan', 'hyderabad', 'sukkur', 'bahawalpur']
    for c in cities:
        if c in t: out['city_hint'] = c.title(); break

    dates = find_all_dates(t)
    if dates: out['date'] = dates[0]  # Use the earliest mentioned date as the start date

    return out


def pick_city(mood, df, city_hint=None):
    if city_hint:
        m = df[df['city'].str.lower() == city_hint.lower()]
        if not m.empty: return m.iloc[0]
    if mood == "Mountains & Adventure":
        f = df[df['region'].isin(["Gilgit-Baltistan", "Khyber Pakhtunkhwa", "Azad Kashmir"])]
    elif mood == "History & Culture":
        p = ['Lahore', 'Multan', 'Peshawar', 'Thatta', 'Taxila', 'Bahawalpur', 'Rawalpindi', 'Sialkot', 'Hyderabad']
        f = df[df['city'].isin(p)]
        if f.empty: f = df[df['region'].isin(["Punjab", "Sindh"])]
    elif mood == "Coastal & Beach":
        f = df[df['city'].isin(['Karachi', 'Gwadar', 'Ormara', 'Pasni', 'Jiwani'])]
        if f.empty: f = df[df['region'].isin(["Sindh", "Balochistan"])]
    else:
        f = df.nlargest(10, 'population')
    return (f if not f.empty else df).sample(1).iloc[0]


# ─────────────────────────────────────────────
# WEATHER — with date-specific forecast
# ─────────────────────────────────────────────
OWKEY = "9faf8675b36ca26e44167a67ca2b0a02"

def get_season(d: date):
    m = d.month
    if m in [12, 1, 2]:  return {"name": "Winter",          "icon": "❄️",  "adj": -8, "tip": "Pack warm clothes! Northern areas may have snow."}
    if m in [3, 4, 5]:   return {"name": "Spring",           "icon": "🌸",  "adj":  2, "tip": "Ideal season — mild temps and blooming valleys."}
    if m in [6, 7, 8, 9]: return {"name": "Monsoon/Summer",  "icon": "🌧️", "adj":  8, "tip": "Hot plains, lush north. Carry an umbrella!"}
    return                        {"name": "Autumn",           "icon": "🍂",  "adj":  0, "tip": "Comfortable temps and beautiful foliage up north."}

def get_weather(lat: float, lon: float, travel_date: date) -> dict:
    """
    Fetches weather for the travel_date.
    - If travel_date is within 5 days  → uses OpenWeatherMap 5-day forecast API
    - If travel_date is beyond 5 days  → uses season-aware intelligent estimation
    - Falls back to demo if no API key is set
    """
    days_ahead = (travel_date - date.today()).days
    season     = get_season(travel_date)

    # ── DEMO mode (no API key) ──
    if OWKEY == "YOUR_OPENWEATHER_API_KEY":
        base_temp = 28 - (lat - 25) * 1.4
        temp      = round(base_temp + season['adj'] + random.uniform(-2, 2), 1)
        season_conds = {
            "Winter":         ["Cold & Clear", "Partly Cloudy", "Foggy Morning", "Cold & Dry"],
            "Spring":         ["Sunny & Pleasant", "Mild Breeze", "Clear Sky", "Warm & Breezy"],
            "Monsoon/Summer": ["Hot & Humid", "Partly Cloudy", "Chance of Rain", "Thundery Showers"],
            "Autumn":         ["Clear Sky", "Comfortable", "Light Breeze", "Sunny & Cool"],
        }
        cond  = random.choice(season_conds.get(season['name'], ["Clear"]))
        rain  = random.randint(0, 70) if "Monsoon" in season['name'] else random.randint(0, 20)
        return {
            "temp":     max(3.0, temp),
            "feels":    round(max(3.0, temp) + random.uniform(-2, 3), 1),
            "desc":     f"{cond} ({season['icon']} {season['name']})",
            "humidity": random.randint(35, 72),
            "wind":     round(random.uniform(1.5, 7.0), 1),
            "rain":     f"{rain}% chance of rain",
            "demo":     True,
            "season":   season,
            "date_used": travel_date.strftime("%B %d, %Y"),
        }

    # ── REAL API: within 5-day forecast window ──
    if 0 <= days_ahead <= 4:
        try:
            url = (f"https://api.openweathermap.org/data/2.5/forecast"
                   f"?lat={lat}&lon={lon}&appid={OWKEY}&units=metric&cnt=40")
            data = requests.get(url, timeout=10).json()
            # Find the forecast entry closest to noon on travel_date
            target_dt = datetime(travel_date.year, travel_date.month, travel_date.day, 12, 0, 0)
            best = min(data['list'], key=lambda x: abs(
                datetime.fromtimestamp(x['dt']) - target_dt
            ))
            rain_3h = best.get('rain', {}).get('3h', 0)
            rain_pct = min(int(rain_3h * 10), 100)   # rough conversion
            return {
                "temp":     round(best['main']['temp'], 1),
                "feels":    round(best['main']['feels_like'], 1),
                "desc":     best['weather'][0]['description'].title(),
                "humidity": best['main']['humidity'],
                "wind":     round(best['wind']['speed'], 1),
                "rain":     f"{rain_pct}% chance of rain",
                "demo":     False,
                "season":   season,
                "date_used": travel_date.strftime("%B %d, %Y"),
            }
        except Exception:
            pass   # fall through to estimation below

    # ── REAL API: beyond forecast window → current weather + season adjustment ──
    try:
        url = (f"https://api.openweathermap.org/data/2.5/weather"
               f"?lat={lat}&lon={lon}&appid={OWKEY}&units=metric")
        d = requests.get(url, timeout=10).json()
        base_temp = round(d['main']['temp'], 1)
        # Adjust current temperature by season difference (rough but meaningful)
        current_season = get_season(date.today())
        temp_adj = season['adj'] - current_season['adj']
        est_temp = round(base_temp + temp_adj, 1)
        return {
            "temp":     est_temp,
            "feels":    round(est_temp + random.uniform(-2, 2), 1),
            "desc":     f"Est. {d['weather'][0]['description'].title()} ({season['icon']} {season['name']})",
            "humidity": d['main']['humidity'],
            "wind":     round(d['wind']['speed'], 1),
            "rain":     "Seasonal estimate",
            "demo":     False,
            "season":   season,
            "date_used": travel_date.strftime("%B %d, %Y"),
        }
    except Exception:
        # Final fallback
        base_temp = 28 - (lat - 25) * 1.4
        temp      = round(base_temp + season['adj'], 1)
        return {
            "temp":     max(3.0, temp),
            "feels":    round(max(3.0, temp) + 1, 1),
            "desc":     f"Seasonal estimate ({season['icon']} {season['name']})",
            "humidity": 55,
            "wind":     3.0,
            "rain":     "Data unavailable",
            "demo":     True,
            "season":   season,
            "date_used": travel_date.strftime("%B %d, %Y"),
        }

# ─────────────────────────────────────────────
# OLLAMA / AI CALL
# ─────────────────────────────────────────────
OLLAMA_URL  = "http://localhost:11434/api/generate"
BACKEND_MDL = "llama3.2"      # change to "llama3" if you pulled that one

def call_ai(city, region, days, budget, travelers, mood, weather, travel_date):
    season_name = weather['season']['name']
    w_info = (f"{weather['desc']}, {weather['temp']}°C, "
              f"{weather['rain']}, Humidity {weather['humidity']}%")
    prompt = f"""You are AI Trip Advisor. Create a detailed {days}-day travel itinerary for:

DESTINATION: {city}, {region}, Pakistan
BUDGET: {budget}
TRAVELERS: {travelers}
MOOD: {mood}
TRAVEL DATE: {travel_date.strftime('%B %d, %Y')} ({season_name} season)
WEATHER CONTEXT FOR THIS DATE: {w_info}

Use EXACTLY this format for every day:

DAY 1 — {(travel_date).strftime('%A, %B %d')}
Weather Forecast: [Write a specific realistic weather prediction for this exact day, mentioning temperature, conditions, and rain chance based on the weather context above]
Morning: [Specific activity with real place names in {city}]
Afternoon: [Specific local food recommendation, mention actual restaurant or dish name]
Evening: [Specific evening activity]
Daily Cost: [Realistic PKR range for {budget} budget]

[Repeat DAY 2, DAY 3 ... for all {days} days]

BUDGET SUMMARY:
Total Estimated Cost: Rs. X,XXX – X,XXX for {travelers} traveler(s)

PACKING TIPS:
• [Tip specific to {season_name} season]
• [Tip specific to {region}]
• [General important tip]

IMPORTANT NOTES:
• [Note specific to {city}]
• [General safety note]

Be specific, use REAL place names in {city}. Keep the tone friendly and helpful."""

    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": BACKEND_MDL, "prompt": prompt, "stream": False},
            timeout=180
        )
        resp.raise_for_status()
        txt = resp.json().get("response", "").strip()
        if txt and len(txt) > 100:
            return txt, True
    except Exception:
        pass
    return None, False

def demo_itin(city, region, days, budget, travelers, mood, weather, travel_date):
    acts = {
        "Mountains & Adventure": [
            ("Jeep safari to the nearest glacier viewpoint",
             f"Chapli Kebab lunch at a riverside dhaba in {city}",
             "Campfire, stargazing and local folk music"),
            ("Trek to a high-altitude lake or alpine meadow",
             "BBQ lunch at base camp with fresh mountain spring water",
             "Explore the local bazaar and ancient culture"),
            ("Rock climbing, zip-lining or white-water rafting",
             "Butter tea and fresh bread at a mountain homestay",
             "Sunset photography from a high ridge"),
        ],
        "History & Culture": [
            (f"Morning tour of {city}'s iconic fort or walled old city",
             f"Lunch at a famous traditional restaurant in {city}",
             f"Evening stroll through the old food street of {city}"),
            ("Visit local archaeological museum or ancient ruins",
             "Famous Biryani or Nihari for lunch",
             "Sufi Qawwali night or cultural performance"),
            ("Guided heritage walking tour with a local historian",
             "Street food: Samosas, Gol Gappay, Dahi Bhalla, Lassi",
             "Shop for local handicrafts, pottery and block prints"),
        ],
        "Coastal & Beach": [
            (f"Sunrise beach walk and harbor boat tour in {city}",
             "Fresh seafood breakfast from the morning catch",
             "Visit the bustling fish market at sunset"),
            ("Snorkeling, swimming or beach cricket with locals",
             "Grilled fish and prawn karahi by the sea",
             "Sunset at the sea-view promenade with chai"),
            ("Mangrove forest eco-tour or nearby island day trip",
             "Fresh lobster at a local seafood shack",
             "Bonfire on the beach and stargazing"),
        ],
        "City Life": [
            (f"Visit {city}'s most iconic landmark and main square",
             "Brunch at a trendy rooftop café with city views",
             f"Evening shopping at {city}'s main market"),
            (f"City food street tour in {city}",
             f"Lunch at {city}'s most popular traditional restaurant",
             "Cinema, bowling alley or cultural center visit"),
            ("Museum, botanical garden or art gallery",
             "High tea at a luxury hotel café",
             "Night food market — BBQ, chaat and street desserts"),
        ],
    }
    costs = {
        "Budget (Under Rs. 5,000/day)":     {"daily": "Rs. 3,500–5,000"},
        "Mid-Range (Rs. 5,000–15,000/day)": {"daily": "Rs. 7,000–12,000"},
        "Luxury (Rs. 15,000+/day)":         {"daily": "Rs. 18,000–30,000"},
    }
    c   = costs.get(budget, costs["Mid-Range (Rs. 5,000–15,000/day)"])
    a   = acts.get(mood, acts["City Life"])
    min_d = int(c['daily'].split("Rs. ")[1].split("–")[0].replace(",", ""))
    grand = min_d * days * travelers
    sn    = weather['season']['name']

    lines = []
    for day in range(1, days + 1):
        act = a[(day - 1) % len(a)]
        dd  = travel_date + timedelta(days=day - 1)

        # Build a realistic per-day weather line using the season
        temp_offset = random.randint(-2, 2)
        day_temp    = round(weather['temp'] + temp_offset, 1)
        rain_offsets = {
            "Monsoon/Summer": random.randint(20, 80),
            "Winter":         random.randint(0, 15),
            "Spring":         random.randint(0, 25),
            "Autumn":         random.randint(0, 20),
        }
        rain_pct = rain_offsets.get(sn, 10)
        day_cond = weather['desc'].replace(" (Demo)", "").replace(f" ({weather['season']['icon']} {sn})", "")
        weather_line = f"{day_cond}, {day_temp}°C. {rain_pct}% chance of rain."

        lines += [
            f"DAY {day} — {dd.strftime('%A, %B %d')}",
            f"Weather Forecast: {weather_line}",
            f"Morning: {act[0]}",
            f"Afternoon: {act[1]}",
            f"Evening: {act[2]}",
            f"Daily Cost: {c['daily']} per person",
            "",
        ]
    lines += [
        "BUDGET SUMMARY:",
        f"Total Estimated Cost: Rs. {grand:,}+ for {travelers} traveler(s) over {days} days",
        "",
        "PACKING TIPS:",
        "• Comfortable shoes and a light daypack",
        "• Sunscreen SPF 50+ and UV sunglasses",
        "• Pakistani Rupees — ATMs rare in remote areas",
        "• Power bank, camera and extra memory cards",
        "",
        "IMPORTANT NOTES:",
        "• Always carry your CNIC or passport",
        f"• Book hotels in {region} well in advance",
        f"• {weather['season']['icon']} {sn} season — plan accordingly.",
    ]
    return "\n".join(lines)


# ─────────────────────────────────────────────
# PDF GENERATION
# ─────────────────────────────────────────────
def make_pdf(city, region, itin, travel_date, gc, gs):
    def cln(text):
        replacements = {
            '\u2014': '-', '\u2013': '-', '\u2019': "'", '\u2018': "'",
            '\u201c': '"', '\u201d': '"', '\u2026': '...', '\u00b0': ' degrees',
            '\u2022': '*', '\u2013': '-',
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text.encode('latin-1', 'replace').decode('latin-1')

    pdf = FPDF()
    pdf.add_page()
    pdf.set_margins(15, 15, 15)

    # Header
    pdf.set_fill_color(30, 31, 32)
    pdf.rect(0, 0, 210, 36, 'F')
    pdf.set_y(10)
    pdf.set_font("Arial", "B", 20)
    pdf.set_text_color(168, 199, 250)
    pdf.cell(0, 10, "AI Trip Advisor", ln=True, align="C")
    pdf.set_font("Arial", "", 9)
    pdf.set_text_color(180, 180, 180)
    pdf.cell(0, 6, "Riphah International University | AI Semester Project 2026", ln=True, align="C")
    pdf.ln(16)

    # Title
    pdf.set_font("Arial", "B", 16)
    pdf.set_text_color(30, 30, 30)
    pdf.cell(0, 10, cln(f"{city}, {region}  -  Travel Itinerary"), ln=True, align="C")
    pdf.set_font("Arial", "", 9)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 6, f"Travel Date: {travel_date.strftime('%B %d, %Y')}   |   Generated: {date.today().strftime('%B %d, %Y')}", ln=True, align="C")
    pdf.ln(3)

    # Maps links
    pdf.set_font("Arial", "BI", 9)
    pdf.set_text_color(37, 99, 235)
    pdf.cell(0, 5, cln(f"Exact Location: {gc}"), ln=True, align="C")
    pdf.cell(0, 5, cln(f"Map Search: {gs}"), ln=True, align="C")
    pdf.ln(4)

    # Divider
    pdf.set_draw_color(168, 199, 250)
    pdf.set_line_width(0.8)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(6)

    pdf.set_font("Arial", size=10)
    pdf.set_text_color(40, 40, 40)
    safe = cln(itin)

    for line in safe.split("\n"):
        line = line.strip()
        if not line:
            pdf.ln(2)
            continue
        if re.match(r'^DAY \d+', line):
            pdf.ln(5)
            pdf.set_fill_color(240, 244, 255)
            pdf.set_text_color(20, 20, 80)
            pdf.set_font("Arial", "B", 12)
            pdf.cell(0, 10, f"  {line}", ln=True, fill=True)
            pdf.set_font("Arial", size=10)
            pdf.set_text_color(40, 40, 40)
        elif any(line.startswith(p) for p in ["Morning:", "Afternoon:", "Evening:", "Weather Forecast:"]):
            pre, _, rest = line.partition(":")
            pdf.set_font("Arial", "B", 10)
            pdf.set_text_color(37, 99, 235) if "Weather" in pre else pdf.set_text_color(60, 70, 80)
            w = 36 if "Weather" in pre else 24
            pdf.cell(w, 6, pre + ":")
            pdf.set_font("Arial", size=10)
            pdf.set_text_color(40, 40, 40)
            pdf.multi_cell(0, 6, rest.strip())
        elif any(line.startswith(s) for s in ["BUDGET SUMMARY", "PACKING TIPS", "IMPORTANT NOTES"]):
            pdf.ln(5)
            pdf.set_font("Arial", "B", 13)
            pdf.set_text_color(10, 20, 30)
            pdf.cell(0, 8, line.replace(":", ""), ln=True)
            pdf.set_draw_color(168, 199, 250)
            pdf.set_line_width(0.4)
            pdf.line(15, pdf.get_y(), 195, pdf.get_y())
            pdf.ln(4)
            pdf.set_font("Arial", size=10)
            pdf.set_text_color(40, 40, 40)
        elif line.startswith("Total Estimated Cost"):
            pdf.set_font("Arial", "B", 10)
            pdf.set_text_color(20, 100, 40)
            pdf.multi_cell(0, 7, line)
            pdf.set_font("Arial", size=10)
            pdf.set_text_color(40, 40, 40)
        else:
            pdf.multi_cell(0, 6, line)

    # Footer
    pdf.set_y(-18)
    pdf.set_draw_color(168, 199, 250)
    pdf.set_line_width(0.4)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.set_font("Arial", "I", 8)
    pdf.set_text_color(160, 160, 160)
    pdf.cell(0, 10, "AI Trip Advisor  |  Riphah International University", align="C")

    tmp = os.path.join(tempfile.gettempdir(), f"{city.replace(' ', '_')}_itinerary.pdf")
    pdf.output(tmp)
    return tmp


# ─────────────────────────────────────────────
# CORE TRIP RUNNER
# ─────────────────────────────────────────────
def run_trip(query, draft):
    days_f      = draft.get('days', 3)
    travelers_f = draft.get('travelers', 2)
    budget_f    = draft.get('budget', "Mid-Range (Rs. 5,000–15,000/day)")
    date_f      = draft.get('date') or date.today() + timedelta(days=7)
    mood_f      = draft.get('mood', 'City Life')

    city_row    = pick_city(mood_f, df, draft.get('city_hint'))
    weather     = get_weather(float(city_row['latitude']), float(city_row['longitude']), date_f)
    gc = gmaps_coord(city_row['latitude'], city_row['longitude'])
    gs = gmaps_search(city_row['city'], city_row['region'])

    itin, is_ai = call_ai(
        city_row['city'], city_row['region'], days_f, budget_f,
        travelers_f, mood_f, weather, date_f
    )
    if not itin:
        itin = demo_itin(
            city_row['city'], city_row['region'], days_f, budget_f,
            travelers_f, mood_f, weather, date_f
        )

    return {
        'city':      city_row['city'],
        'region':    city_row['region'],
        'lat':       float(city_row['latitude']),
        'lon':       float(city_row['longitude']),
        'weather':   weather,
        'itin':      itin,
        'is_ai':     is_ai,
        'mood':      mood_f,
        'days':      days_f,
        'travelers': travelers_f,
        'budget':    budget_f,
        'date':      date_f,
        'gc':        gc,
        'gs':        gs,
        'query':     query,
    }


# ─────────────────────────────────────────────
# RENDER TRIP RESULT
# ─────────────────────────────────────────────
def render_trip_result(r, msg_index):
    """Renders the full trip result card inside the chat."""

    # Hero card
    st.markdown(f"""
    <div class="result-hero">
        <div style="font-size:0.7rem;font-weight:700;letter-spacing:2px;
             text-transform:uppercase;color:var(--primary);margin-bottom:8px;">
            📍 Recommended Destination
        </div>
        <div style="font-size:clamp(1.8rem,5vw,3rem);font-weight:600;
             color:#FFF;line-height:1.1;margin-bottom:4px;">
            {r['city']}
        </div>
        <div style="font-size:0.85rem;color:var(--muted);letter-spacing:1.2px;
             text-transform:uppercase;margin-bottom:18px;">
            {r['region']} · Pakistan
        </div>
        <div style="display:flex;gap:10px;flex-wrap:wrap;">
            <a href="{r['gc']}" target="_blank"
               style="display:inline-flex;align-items:center;gap:8px;
               background:var(--surface);border:1px solid var(--border);color:var(--text);
               border-radius:999px;padding:8px 18px;font-size:0.88rem;font-weight:600;text-decoration:none;">
               🗺️ Exact Location
            </a>
            <a href="{r['gs']}" target="_blank"
               style="display:inline-flex;align-items:center;gap:8px;
               background:var(--surface);border:1px solid var(--border);color:var(--text);
               border-radius:999px;padding:8px 18px;font-size:0.88rem;font-weight:600;text-decoration:none;">
               🔍 Map Search
            </a>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Trip summary pills
    w_date = r['weather'].get('date_used', r['date'].strftime('%b %d'))
    pills = [
        ("📅", f"{r['days']} Days"),
        ("👥", f"{r['travelers']} Travelers"),
        ("💰", r['budget'].split('(')[0].strip()),
        ("🎭", r['mood']),
        ("🌡️", f"{r['weather']['temp']}°C on {w_date}"),
    ]
    ph = " ".join(
        f'<span style="background:var(--surface);border:1px solid var(--border);'
        f'color:var(--text);border-radius:999px;padding:5px 14px;font-size:0.85rem;'
        f'white-space:nowrap;display:inline-block;margin:3px;">{i} {t}</span>'
        for i, t in pills
    )
    st.markdown(f'<div style="margin-bottom:20px;">{ph}</div>', unsafe_allow_html=True)

    # Weather notice
    if r['weather'].get('demo'):
        st.info(f"⚡ Weather shown is a season-based estimate for {w_date}. Add your OpenWeatherMap API key for real forecasts.")
    else:
        st.success(f"✅ Live weather data fetched for {w_date}.")

    # Tabs
    tab1, tab2, tab3 = st.tabs(["🗓️ Itinerary", "💰 Budget", "📋 Guide & Tips"])

    with tab1:
        ai_label = "AI Trip Advisor" if r['is_ai'] else "Demo Mode"
        st.markdown(
            f"<div style='font-size:0.8rem;color:var(--primary);margin-bottom:14px;'>✓ Generated by {ai_label}</div>",
            unsafe_allow_html=True
        )

        day_open = False
        day_color_idx = 0
        accent_colors = ["#A8C7FA", "#34D399", "#F472B6", "#FB923C", "#A78BFA", "#F5C842"]

        for line in r['itin'].split('\n'):
            line = line.strip()
            if not line:
                continue

            if re.match(r'^DAY \d+', line):
                if day_open:
                    st.markdown("</div></div>", unsafe_allow_html=True)
                acc = accent_colors[day_color_idx % len(accent_colors)]
                day_color_idx += 1
                st.markdown(f"""
                <div class="day-card">
                    <div class="day-header" style="border-left:4px solid {acc};">
                        📅 {line}
                    </div>
                    <div style="padding:18px 0 4px;">
                """, unsafe_allow_html=True)
                day_open = True

            elif any(line.startswith(p) for p in ["Morning:", "Afternoon:", "Evening:", "Weather Forecast:"]):
                prefix, _, rest = line.partition(":")
                ic = {"Morning": "🌅", "Afternoon": "☀️",
                      "Evening": "🌙", "Weather Forecast": "☁️"}.get(prefix, "•")
                st.markdown(f"""
                <div class="act-row">
                    <div class="act-icon">{ic}</div>
                    <div>
                        <div class="act-title">{prefix}</div>
                        <div style="color:var(--text);font-size:0.95rem;">{rest.strip()}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            elif line.startswith("Daily Cost:"):
                _, _, cost = line.partition(":")
                st.markdown(
                    f'<div style="padding:10px 18px 14px;margin-top:8px;border-top:1px solid var(--border);'
                    f'font-weight:600;color:var(--primary);">💰 {cost.strip()}</div>',
                    unsafe_allow_html=True
                )
                day_open = False

            elif any(line.startswith(s) for s in ["BUDGET SUMMARY", "PACKING TIPS", "IMPORTANT NOTES"]):
                break

        if day_open:
            st.markdown("</div></div>", unsafe_allow_html=True)

    with tab2:
        costs_map = {
            "Budget (Under Rs. 5,000/day)":     {"hotel": "Rs. 800–1,500",    "food": "Rs. 1,000–2,000", "transport": "Rs. 500–1,000",   "daily": "Rs. 3,500–5,000"},
            "Mid-Range (Rs. 5,000–15,000/day)": {"hotel": "Rs. 2,500–5,000",  "food": "Rs. 2,000–4,000", "transport": "Rs. 1,500–3,000", "daily": "Rs. 7,000–12,000"},
            "Luxury (Rs. 15,000+/day)":         {"hotel": "Rs. 8,000–15,000", "food": "Rs. 5,000–8,000", "transport": "Rs. 3,000–6,000", "daily": "Rs. 18,000–30,000"},
        }
        c_key = next((k for k in costs_map if k.split()[0] in r['budget']), "Mid-Range (Rs. 5,000–15,000/day)")
        c = costs_map[c_key]
        min_d = int(c['daily'].split("Rs. ")[1].split("–")[0].replace(",", ""))
        grand = min_d * r['days'] * r['travelers']
        st.markdown(f"""
        <div style="background:var(--surface);border:1px solid var(--border);border-radius:16px;overflow:hidden;">
        <table style="width:100%;border-collapse:collapse;font-size:0.95rem;">
            <tr><td style="padding:14px 18px;border-bottom:1px solid var(--border);color:var(--text);">🏨 Hotel (Per Person/Day)</td>
                <td style="padding:14px 18px;text-align:right;border-bottom:1px solid var(--border);color:var(--text);">{c['hotel']}</td></tr>
            <tr><td style="padding:14px 18px;border-bottom:1px solid var(--border);color:var(--text);">🍽️ Food (Per Person/Day)</td>
                <td style="padding:14px 18px;text-align:right;border-bottom:1px solid var(--border);color:var(--text);">{c['food']}</td></tr>
            <tr><td style="padding:14px 18px;border-bottom:1px solid var(--border);color:var(--text);">🚗 Transport (Per Person/Day)</td>
                <td style="padding:14px 18px;text-align:right;border-bottom:1px solid var(--border);color:var(--text);">{c['transport']}</td></tr>
            <tr><td style="padding:16px 18px;color:#FFF;font-weight:700;font-size:1.05rem;">
                    🧳 Grand Total
                    <span style="font-weight:400;font-size:0.82rem;color:var(--muted);">
                    ({r['travelers']}p × {r['days']}d)</span>
                </td>
                <td style="padding:16px 18px;text-align:right;color:var(--primary);font-weight:700;font-size:1.1rem;">
                    Rs. {grand:,}+
                </td>
            </tr>
        </table></div>
        <div style="font-size:0.75rem;color:#555;margin-top:6px;padding-left:4px;">
            * Carry 20% extra for entrance fees, tips & surprises.
        </div>
        """, unsafe_allow_html=True)

    with tab3:
        w = r['weather']
        st.markdown(f"""
        <div style="background:var(--surface);border:1px solid var(--border);border-radius:14px;
             padding:18px;margin-bottom:18px;">
            <div style="font-weight:600;color:#FFF;margin-bottom:8px;">
                🌤️ Weather for {w.get('date_used', r['date'].strftime('%B %d, %Y'))}
            </div>
            <p style="color:var(--muted);margin:0;">
                {w['desc']}, {w['temp']}°C (feels like {w['feels']}°C).
                {w['rain']}. Humidity {w['humidity']}%, Wind {w['wind']} m/s.
            </p>
        </div>
        """, unsafe_allow_html=True)

        tips = [
            ("✓", "#34D399", "Comfortable shoes and a light daypack"),
            ("✓", "#34D399", "Sunscreen SPF 50+ and UV sunglasses"),
            ("✓", "#34D399", "Pakistani Rupees (PKR) — ATMs rare in remote areas"),
            ("✓", "#34D399", "Power bank, camera and extra memory cards"),
            ("✓", "#34D399", "Offline maps — Maps.me works great in Pakistan"),
            ("✓", "#34D399", "Always carry your CNIC or passport for ID checks"),
            ("✓", "#34D399", f"Book hotels in {r['region']} well in advance"),
        ]
        th = "".join(
            f'<div style="display:flex;gap:12px;padding:10px 0;border-bottom:1px solid var(--border);'
            f'color:var(--text);font-size:0.9rem;">'
            f'<span style="color:{col};font-weight:bold;flex-shrink:0;">{ic}</span>{tip}</div>'
            for ic, col, tip in tips
        )
        st.markdown(
            f'<div style="background:var(--surface);border:1px solid var(--border);'
            f'border-radius:14px;padding:8px 20px;">{th}</div>',
            unsafe_allow_html=True
        )

    # ── PDF — on-demand button (doesn't auto-generate) ──
    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    key = f"show_pdf_{msg_index}"
    if key not in st.session_state:
        st.session_state[key] = False

    st.markdown('<div class="pdf-btn">', unsafe_allow_html=True)
    if st.button("📄  Generate PDF Itinerary", key=f"pdf_btn_{msg_index}", use_container_width=True):
        st.session_state[key] = True
    st.markdown('</div>', unsafe_allow_html=True)

    if st.session_state[key]:
        try:
            with st.spinner("Building your PDF..."):
                pdf_path = make_pdf(r['city'], r['region'], r['itin'], r['date'], r['gc'], r['gs'])
            with open(pdf_path, "rb") as f:
                pdf_bytes = f.read()
            try:
                os.remove(pdf_path)
            except:
                pass
            st.download_button(
                label=f"⬇️  Download {r['city']} Trip Plan — PDF",
                data=pdf_bytes,
                file_name=f"{r['city'].replace(' ', '_')}_Trip_{r['date'].strftime('%b%Y')}.pdf",
                mime="application/pdf",
                use_container_width=True,
                key=f"dl_{msg_index}"
            )
        except Exception as e:
            st.error(f"PDF error: {e}. Run: pip install fpdf2")


# ─────────────────────────────────────────────
# MAIN CHAT FLOW
# ─────────────────────────────────────────────

# ── Welcome screen (shown when no messages yet) ──
if not st.session_state.messages:
    st.markdown("""
    <div style="text-align:center;margin-top:10px;margin-bottom:40px;">
        <h1>Hello, traveler.</h1>
        <p style="color:var(--muted);font-size:2.2rem !important;">
            Where in Pakistan will you explore next?
        </p>
    </div>
    """, unsafe_allow_html=True)

    # 2×2 suggestion grid
    suggs = st.session_state.suggestions
    col1, col2 = st.columns(2, gap="medium")
    for i, (icon, text, sub) in enumerate(suggs):
        with (col1 if i % 2 == 0 else col2):
            st.markdown('<div class="sugg-card">', unsafe_allow_html=True)
            if st.button(f"{icon}  {text}\n\n{sub}", key=f"sg{i}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": text})
                st.session_state.is_loading = True
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:30px'></div>", unsafe_allow_html=True)

# ── Render all existing messages ──
for idx, msg in enumerate(st.session_state.messages):
    if msg["role"] == "user":
        st.markdown(f"""
        <div class="chat-user">
            <div class="chat-user-bubble">{msg["content"]}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        if msg.get("type") == "trip_result":
            render_trip_result(msg["data"], idx)
        else:
            st.markdown(f"""
            <div class="chat-bot">
                <div class="chat-bot-bubble">{msg["content"]}</div>
            </div>
            """, unsafe_allow_html=True)

# ── Process pending AI response ──
if st.session_state.is_loading:
    last_user = [m for m in st.session_state.messages if m["role"] == "user"][-1]["content"]

    # Greeting?
    if is_greeting(last_user):
        st.session_state.messages.append({
            "role": "assistant",
            "content": "Hello! I'm your AI Trip Advisor 🌍 Ready to plan your perfect Pakistan trip. Just tell me where you'd like to go!"
        })
        st.session_state.is_loading = False
        st.rerun()

    # Waiting for days answer?
    elif st.session_state.awaiting_days:
        days = extract_days(last_user)
        if days:
            st.session_state.trip_draft['days'] = days
            st.session_state.awaiting_days = False
            with st.spinner("Planning your trip..."):
                res = run_trip(
                    st.session_state.trip_draft.get('original_query', last_user),
                    st.session_state.trip_draft
                )
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"Here is your personalized trip to **{res['city']}**!",
                "type": "trip_result",
                "data": res
            })
            st.session_state.is_loading = False
            st.rerun()
        else:
            st.session_state.messages.append({
                "role": "assistant",
                "content": "I didn't catch the number of days. Could you reply with just a number — like **3** or **5 days**?"
            })
            st.session_state.is_loading = False
            st.rerun()

    # Fresh query
    else:
        params = analyze(last_user)
        st.session_state.trip_draft.update(params)
        st.session_state.trip_draft['original_query'] = last_user

        # If date was detected, confirm it friendly
        if params.get('date'):
            confirmed_date = params['date']
            st.session_state.trip_draft['date'] = confirmed_date

        if not st.session_state.trip_draft.get('days'):
            st.session_state.awaiting_days = True
            date_note = ""
            if params.get('date'):
                date_note = f" I've noted your travel date as **{params['date'].strftime('%B %d, %Y')}**."
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"Great choice!{date_note} For how many days are you planning to stay?"
            })
            st.session_state.is_loading = False
            st.rerun()
        else:
            with st.spinner("Planning your trip..."):
                res = run_trip(last_user, st.session_state.trip_draft)
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"Here is your personalized trip to **{res['city']}**!",
                "type": "trip_result",
                "data": res
            })
            st.session_state.is_loading = False
            st.rerun()

# ── Native Streamlit chat input (Enter to submit) ──
query = st.chat_input("Ask AI Trip Advisor...")
if query:
    st.session_state.messages.append({"role": "user", "content": query.strip()})
    st.session_state.is_loading = True
    st.rerun()

# ── Mic injected into chat input via JS ──
components.html("""
<script>
const parentDoc = window.parent.document;

function initMic() {
    const container = parentDoc.querySelector('[data-testid="stChatInput"]');
    if (!container) { setTimeout(initMic, 600); return; }
    if (parentDoc.getElementById('custom-mic-btn')) return;

    const btn = parentDoc.createElement('button');
    btn.id = 'custom-mic-btn';
    btn.title = 'Click to speak';
    btn.innerHTML = `<svg width="22" height="22" viewBox="0 0 24 24" fill="none"
        stroke="#C4C7C5" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
        <rect x="9" y="2" width="6" height="11" rx="3"/>
        <path d="M5 10v2a7 7 0 0 0 14 0v-2"/>
        <line x1="12" y1="19" x2="12" y2="22"/>
        <line x1="8" y1="22" x2="16" y2="22"/>
    </svg>`;

    btn.style.cssText = [
        'background:transparent','border:none','cursor:pointer',
        'padding:6px','display:flex','align-items:center','justify-content:center',
        'position:absolute','right:54px','bottom:8px','z-index:999',
        'border-radius:50%','transition:background 0.2s'
    ].join(';');

    btn.onmouseover = () => btn.style.background = 'rgba(255,255,255,0.08)';
    btn.onmouseout  = () => { if (!recognizing) btn.style.background = 'transparent'; };

    container.style.position = 'relative';
    container.appendChild(btn);

    let recognizing = false;
    let recognition;

    btn.onclick = function(e) {
        e.preventDefault();
        if (recognizing) { recognition.stop(); return; }
        if (!('webkitSpeechRecognition' in window.parent || 'SpeechRecognition' in window.parent)) {
            alert("Voice input requires Google Chrome."); return;
        }
        const SR = window.parent.SpeechRecognition || window.parent.webkitSpeechRecognition;
        recognition = new SR();
        recognition.continuous    = false;
        recognition.interimResults = true;
        recognition.lang = 'en-US';

        const ta = parentDoc.querySelector('[data-testid="stChatInput"] textarea');
        const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;

        recognition.onstart = () => {
            recognizing = true;
            btn.querySelector('svg').setAttribute('stroke', '#F87171');
            btn.style.background = 'rgba(248,113,113,0.1)';
        };
        recognition.onresult = (ev) => {
            let final = '', interim = '';
            for (let i = ev.resultIndex; i < ev.results.length; i++) {
                if (ev.results[i].isFinal) final += ev.results[i][0].transcript;
                else interim += ev.results[i][0].transcript;
            }
            if (ta) {
                setter.call(ta, final || interim);
                ta.dispatchEvent(new Event('input', { bubbles: true }));
            }
        };
        recognition.onend = () => {
            recognizing = false;
            btn.querySelector('svg').setAttribute('stroke', '#C4C7C5');
            btn.style.background = 'transparent';
        };
        recognition.onerror = () => {
            recognizing = false;
            btn.querySelector('svg').setAttribute('stroke', '#C4C7C5');
            btn.style.background = 'transparent';
        };
        recognition.start();
    };
}

initMic();
</script>
""", height=0)