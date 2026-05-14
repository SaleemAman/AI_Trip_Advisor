# ✈️ AI Trip Advisor — Smart Pakistan Tourism Planner

> **Riphah International University | AI Semester Project 2026**
> A conversational AI chatbot that plans personalised trips across Pakistan using Machine Learning, NLP, and Live Weather Intelligence.

---

## 📌 Project Overview

AI Trip Advisor is a full-stack AI-powered travel planning application built with Python and Streamlit. It takes a natural-language query from the user (e.g., *"Plan a 5-day trip to Hunza for 2 people on a mid budget"*), extracts structured travel parameters using NLP, classifies the travel mood using a trained Random Forest model, fetches live weather for the travel date, generates a complete day-by-day itinerary via a local LLM (Llama3.2 via Ollama) or a smart rule-based engine, and produces a downloadable branded PDF itinerary — all within a sleek dark-themed chat interface.

---

## 🧠 AI & ML Features

| Feature | Technology |
|---|---|
| Travel Mood Classification | Random Forest Classifier (scikit-learn) |
| Natural Language Parsing | Regex-based NLP (Python `re` module) |
| Itinerary Generation | Ollama / Llama3.2 (local LLM) with rule-based fallback |
| Weather Intelligence | OpenWeatherMap API + Seasonal Estimation |
| PDF Report Generation | fpdf2 |
| Web Application | Streamlit |

---

## 📂 Repository Structure

AI_Trip_Advisor/
│
├── app.py              # Main application — all AI, ML, NLP, UI, and PDF logic
├── pakistan.csv        # Dataset — Pakistani cities with geographic data
├── pyproject.toml      # Project metadata and dependencies
├── uv.lock             # Dependency lock file
└── README.md           # This file

---

## 📊 Dataset

**File:** `pakistan.csv`
**Source:** GeoNames / WikiData geographic data for Pakistan
**Records:** ~3,400+ rows | filtered to ~1,200+ usable city records

| Column | Description |
|---|---|
| `city` | Name of the city or town |
| `region` | Province (Punjab, Sindh, Gilgit-Baltistan, etc.) |
| `latitude` | Geographic latitude |
| `longitude` | Geographic longitude |
| `population` | Estimated population |

**ML Usage:** `latitude`, `longitude`, and `population` are used as features to train a Random Forest classifier that predicts travel mood category from geographic context.

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/SaleemAman/AI_Trip_Advisor.git
cd AI_Trip_Advisor
```

### 2. Install Dependencies
```bash
pip install streamlit pandas scikit-learn fpdf2 requests
```

### 3. (Optional) Set Up Ollama for AI Itineraries
```bash
# Install Ollama from https://ollama.com
ollama pull llama3.2
```
> Without Ollama, the app uses a smart rule-based demo engine automatically.

### 4. Run the App
```bash
streamlit run app.py
```

### 5. Open in Browser
Navigate to **http://localhost:8501**

---

## 🗺️ How It Works
User Query (Natural Language)
│
▼
NLP Parsing (analyze())
┌─────────────────────────────┐
│ City · Days · Date · Budget │
│ Travelers · Mood            │
└─────────────────────────────┘
│
▼
ML Classification (Random Forest)
→ Predicts: Adventure / History & Culture / Coastal / City Life
│
▼
Destination Selection (pick_city())
→ Filters dataset by mood & region
│
▼
Weather Intelligence (get_weather())
→ Live API (0–4 days) or Seasonal Estimate (5+ days)
│
▼
Itinerary Generation
→ Primary:  Ollama / Llama3.2 (AI)
→ Fallback: Rule-based demo engine
│
▼
Streamlit UI + PDF Export
---

## 📸 Features

- 💬 **Conversational Chat Interface** — dark-themed, animated bubbles
- 🗓️ **Smart Date Parsing** — understands "May 15th", "next Friday", date ranges
- 🌤️ **Live Weather** — real forecast for near dates, seasonal estimate for future dates
- 🤖 **AI Itineraries** — powered by Llama3.2 when Ollama is available
- 📄 **PDF Export** — branded, multi-page downloadable trip reports
- 🗺️ **Google Maps Integration** — exact coordinate and search links for every destination
- 🎙️ **Voice Input** — microphone button via Web Speech API (Chrome)
- 📋 **Trip History** — sidebar with all previously generated trips

---

## ⚙️ Configuration

Set your OpenWeatherMap API key in `app.py` (line ~529):
```python
OWKEY = "YOUR_OPENWEATHER_API_KEY"
```
Get a free key at: https://openweathermap.org/api

For Ollama (AI itineraries), ensure the service is running locally:
```bash
ollama serve   # Start Ollama server
```

---

## 📦 Dependencies

| Package | Version | Purpose |
|---|---|---|
| streamlit | >=1.57.0 | Web application framework |
| pandas | >=3.0.2 | Dataset loading and preprocessing |
| scikit-learn | Standard | Machine learning (Random Forest) |
| fpdf2 | >=2.8.7 | PDF generation |
| requests | Built-in | API calls (weather, Ollama) |

---

## 🎓 Academic Information

| Field | Details |
|---|---|
| University | Riphah International University |
| Department | Computer Science |
| Course | Artificial Intelligence |
| Year | 2025–2026 |
| Student | Saleem Aman |

---

## 📄 License

This project is submitted as an academic semester project. All rights reserved by the author.

---

*Built with Python, Streamlit, scikit-learn, and Llama3.2*

