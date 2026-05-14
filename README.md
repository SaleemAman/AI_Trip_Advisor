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
