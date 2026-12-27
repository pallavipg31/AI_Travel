# AI-Based Personalized Travel Itinerary Recommendation System Using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![Database](https://img.shields.io/badge/Database-SQLite-lightgrey.svg)](https://sqlite.org/)
[![Plotly](https://img.shields.io/badge/Visualizations-Plotly-purple.svg)](https://plotly.com/)

An intelligent travel recommendation and itinerary planning system. Rather than providing static tourist listings, this application combines **Travel Date Selection**, **Geolocation & Location Discovery**, **K-Means Clustering**, **StandardScaler normalization**, **Cosine Similarity ranking**, **time-aware chronological scheduling**, **weather adaptability**, **multi-category budget optimization**, and **explainable AI** to automatically construct personalized day-by-day itineraries.

---

## 1. Project Overview

Planning a trip often involves searching fragmented sources for destinations, estimating transit times, balancing hotel and activity costs, and adjusting for unexpected weather. 

The **AI-Based Personalized Travel Itinerary Recommendation System** automates this end-to-end process:
- Users select starting location (via **Current Location Geolocation** or **Manual Search**) and target destination.
- Users choose their **Travel Start Date** and **Travel End Date**, with trip duration calculated automatically.
- Destination weather is evaluated specifically for the selected calendar dates (with live forecast API integration and realistic historical/seasonal climate fallback beyond the 5-day horizon).
- The system groups destinations using unsupervised **K-Means clustering** with dynamic, data-driven profile names.
- Activities are filtered for operating hours and **closed days** (e.g. museums closed on Mondays) and ranked via a **hybrid scoring engine** incorporating cosine similarity, user preferences, tourist ratings, popularity, and daily weather.
- A **time-aware scheduler** builds non-overlapping daily timelines with travel times, opening hours, and dedicated meal breaks.
- A **budget optimizer** automatically splits expenditures across 5 categories and auto-downgrades stays or transit if the user's budget is exceeded, ensuring the trip is never rejected.
- Each recommendation includes an **Explainable AI (XAI)** breakdown explaining *why* each spot was chosen.

---

## 2. Updated System Architecture

```
            USER
              │
      ┌───────┴────────┐
      ▼                ▼
CURRENT LOCATION   DESTINATION
      │                │
      └───────┬────────┘
              ▼
         TRAVEL DATES
              │
              ▼
     USER PREFERENCES
              │
              ▼
      ML RECOMMENDER
              │
   ┌──────────┼──────────┐
   ▼          ▼          ▼
K-MEANS   SIMILARITY   BUDGET
   │          │          │
   └──────────┼──────────┘
              ▼
         WEATHER API
              │
              ▼
      TIME SCHEDULING
              │
              ▼
   WEATHER ADAPTATION
              │
              ▼
    ITINERARY GENERATOR
              │
              ▼
   EXPLAINABLE RESULTS
              │
              ▼
       STREAMLIT APP
```

---

## 3. Key Enhancements: Dates, Geolocation & Weather

### 1. Travel Date Selection & Calendar Day Assignment
- **Mandatory Date Pickers**: Users select `Travel Start Date` and `Travel End Date`.
- **Automatic Duration Calculation**: `Trip Duration = End Date - Start Date + 1`. The user is never asked to enter days separately.
- **Validations**: Ensures End Date $\ge$ Start Date, Start Date is not in the past for future travel, and bounds trip duration reasonably ($\le$ 14 days).
- **Day-by-Day Assignment**: Every scheduled day displays its actual calendar date and weekday name (e.g., `🌿 Day 1 — Thursday, 15 October 2026`).

### 2. Current Location / Geolocation & Privacy
- **Two Location Options**:
  - `📍 Use My Current Location`
  - `🔎 Enter Starting Location Manually`
- **Transparent Privacy**: Users are asked for browser permission with an explicit notice explaining that coordinates are used only to compute starting city and journey times. Exact location is never permanently tracked.
- **Graceful Error Handling**: If permission is denied or location is unavailable, displays:
  `⚠️ Unable to access your current location. Please enter your starting location manually.`
- **Reverse Geocoding**: Converts device coordinates to nearest recognized city via OpenStreetMap Nominatim with offline fallback.
- **Starting Point Only**: Current location serves solely as the starting point; destinations remain separate.

### 3. Destination-Based Weather with Forecast Horizon Awareness
- **Target Coordinates**: Weather is retrieved for the **Selected Destination** (not the starting point).
- **Forecast Horizon Awareness**: Weather APIs have limited forecast horizons (typically 5 days). For trips planned in advance (e.g. October 2026):
  - Displays: `ℹ️ Live weather forecast is not yet available for this date. Recommendations are based on historical/dataset weather suitability.`
  - Employs realistic seasonal climate data for that destination and month.
  - Does NOT invent fake live weather data.
- **Daily Weather Metrics**: Displays temperature (°C), rain probability (%), condition icon, and text.
- **Weather Adaptation**: If rain is expected on a specific day, outdoor treks/viewpoints are reduced and indoor cultural spots/museums are prioritized, with an alert:
  `🌧️ Weather Adaptation: Rain is expected on this day, so outdoor activities have been reduced and indoor alternatives have been recommended.`

### 4. Closed Days & Operating Hours
- Activities check operating hours and weekly closures (e.g. `closed_days = "Monday"` for museums/forts).
- Activities closed on a specific calendar weekday are skipped for that day, ensuring feasible plans.

### 5. Inter-City Journey Estimation
- Computes estimated road distance and travel time from Starting Point to Destination:
  `🚗 Approximate journey: Bengaluru → Coorg (~269 km, est. 5h 22m driving)`
- Labeled clearly as an estimate.

---

## 4. Machine Learning & Data Science Methodology

### Feature Space & Preprocessing
Destinations and activities are represented across a normalized numerical feature space:
- Interest Scores ($[0.0, 1.0]$): `nature_score`, `adventure_score`, `heritage_score`, `beach_score`, `temple_score`, `shopping_score`, `food_score`, `relaxation_score`, `wildlife_score`, `photography_score`.
- Logistics & Quality: `avg_cost_per_day`, `popularity_score`, `tourist_rating`.

### Unsupervised K-Means Clustering
1. **Normalization**: Features are standardized using `StandardScaler` ($\mu=0, \sigma=1$).
2. **Model**: Scikit-Learn's `KMeans(n_clusters=5, random_state=42, n_init=10)` partitions destinations into coherent clusters.
3. **Data-Driven Labeling**: Cluster labels are derived dynamically from centroid feature averages (e.g., *"Nature & Tranquility"*, *"Heritage & Spiritual"*).
4. **Model Persistence**: Serialized to `models/kmeans.pkl` and `models/scaler.pkl`.

### Similarity & Scoring Formula
$$\text{Score} = w_i \cdot \text{InterestMatch} + w_c \cdot \text{ClusterSim} + w_r \cdot \text{RatingNorm} + w_p \cdot \text{Popularity} + w_w \cdot \text{WeatherFactor} + w_b \cdot \text{BudgetFactor}$$
- $w_i = 0.35$ (User Interest Match)
- $w_c = 0.15$ (Cluster Bonus)
- $w_r = 0.15$ (Tourist Rating)
- $w_p = 0.10$ (Popularity)
- $w_w = 0.15$ (Weather Suitability)
- $w_b = 0.10$ (Budget Feasibility)

---

## 5. Technologies Used

- **Language**: Python 3.10+
- **Web Framework**: Streamlit
- **Machine Learning**: Scikit-Learn, Joblib
- **Data Manipulation**: Pandas, NumPy
- **Visualizations**: Plotly, Matplotlib
- **Database**: SQLite3
- **Geolocation & Mapping**: OpenStreetMap Nominatim, Streamlit Map
- **External APIs**: OpenWeatherMap API, Google Gemini API (Optional)
- **Environment Management**: Python-dotenv

---

## 6. Project Structure

```
AI_Travel/
├── data/
│   ├── destinations.csv      # 16 destinations with coordinates, state, country, ML scores
│   ├── activities.csv        # 86 curated activities with hours, costs, outdoor flags, closed_days
│   └── hotels.csv            # Stays across Budget, Mid-Range, and Luxury tiers
├── models/
│   ├── kmeans.pkl            # Trained Scikit-Learn K-Means model
│   └── scaler.pkl            # Trained StandardScaler model
├── database/
│   └── travel.db             # SQLite database storing itineraries & master tables
├── app.py                    # Main Streamlit dashboard application
├── geolocation.py            # Geolocation module, reverse geocoding, manual fallback
├── recommender.py            # Hybrid recommendation & scoring engine
├── clustering.py             # K-Means clustering and data-driven cluster profiling
├── itinerary.py              # Date-aware & time-aware day-by-day scheduler
├── budget.py                 # 5-category budget allocator and auto-optimizer
├── weather_api.py            # Date-aware weather fetch with seasonal fallback & horizon notice
├── places_api.py             # Geocoding & map coordinate helpers
├── preprocessing.py          # Data cleaning, validation, and feature extraction
├── database.py               # SQLite schema, master seeding, and CRUD operations
├── nlp_parser.py             # Natural language preference parser
├── visualization.py          # Plotly dashboard charts (clusters, radar, donuts)
├── config.py                 # Central configuration, scoring weights, and constants
├── tests_pipeline.py         # Comprehensive unit test suite
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variables template
├── .env                      # Local environment configuration
├── .gitignore                # Git ignore rules
└── README.md                 # Project documentation
```

---

## 7. Installation & Running

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables (Optional)
```bash
cp .env.example .env
```
Inside `.env`:
```ini
OPENWEATHER_API_KEY=
GEMINI_API_KEY=
```
> **Note**: The application has full offline fallbacks and runs 100% out-of-the-box without API keys.

### 3. Run Unit Tests
```bash
python tests_pipeline.py
```

### 4. Launch the Streamlit Web App
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 8. Verified Sample Test Case

- **Starting Location**: Bengaluru
- **Destination**: Coorg
- **Start Date**: 15 October 2026
- **End Date**: 17 October 2026
- **Travelers**: 2
- **Budget**: ₹15,000
- **Interests**: Nature + Adventure
- **Food**: Local Food
- **Transportation**: Car
- **Accommodation**: Budget

### Generated Result:
- **Duration**: Automatically calculated as 3 Days (15 Oct – 17 Oct 2026).
- **Journey**: `🚗 Approximate journey: Bengaluru → Coorg (~269 km, est. 5h 22m driving)`.
- **Weather Summary**: 22°C, 25% rain probability, Partly Cloudy with live forecast horizon notice.
- **Itinerary**:
  - `🌿 Day 1 — Thursday, 15 October 2026`: Tadiandamol Peak Trek $\rightarrow$ Lunch $\rightarrow$ Abbey Falls $\rightarrow$ Evening Leisure.
  - `🌿 Day 2 — Friday, 16 October 2026`: Namdroling Monastery $\rightarrow$ Lunch $\rightarrow$ Raja's Seat View $\rightarrow$ Coffee Plantation Tour.
  - `🌿 Day 3 — Saturday, 17 October 2026`: Dubare Elephant Camp $\rightarrow$ Lunch $\rightarrow$ Kodava Heritage Experience $\rightarrow$ Madikeri Fort & Museum.
- **Budget**: Final cost ₹10,703 (under ₹15,000 budget with ₹4,297 surplus). Stay at Zostel Coorg (Budget) at ₹950/night.
- **Explainability**: Each activity features expandable reasons detailing weather suitability, category alignment, and budget fit.
