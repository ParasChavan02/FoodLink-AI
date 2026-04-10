# 🌱 FoodLink AI - Smart Food Waste Redistribution System

**Connecting Food Donors with Receivers to Eliminate Hunger and Protect Our Planet**

![FoodLink AI](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square) ![Streamlit](https://img.shields.io/badge/Streamlit-Latest-red?style=flat-square) ![AI/ML](https://img.shields.io/badge/ML-Linear%20Regression-yellow?style=flat-square) ![SDG](https://img.shields.io/badge/SDG-2%20&%2012-green?style=flat-square)

## 🎯 Problem Statement

Every day, **1 billion tons of food is wasted globally** while **868 million people face hunger**. This waste contributes to:
- 🌍 **10% of global greenhouse gas emissions**
- 💰 **$1 trillion economic loss annually**
- 🚫 **8% of global land degradation**

## 💡 Our Solution

FoodLink AI bridges the gap between food donors (restaurants, hostels, mess) and receivers (NGOs, volunteers) through:
- 🤖 **AI-Powered Matching System** - Connects surplus food with nearest receivers
- 📊 **Predictive Analytics** - Forecasts waste patterns to help donors reduce production
- ⚡ **Real-time Notifications** - Alerts for urgent food items nearing expiry
- 📍 **Smart Sorting** - Prioritizes by urgency and proximity

## 🚀 Features

### 1. **User Roles**
- 👨‍🍳 **Donor** - Add surplus food, track donations, view analytics
- 🤝 **Receiver** - Search food, accept requests, manage pickup

### 2. **Food Listing Module**
- Add food items with: type, quantity, expiry time, location
- Real-time status tracking (Available → Accepted)
- Urgency levels: 🔴 High | 🟡 Medium | 🟢 Low

### 3. **AI Prediction Module**
- Linear Regression model trained on global food waste data
- Predicts surplus food based on historical patterns
- Features: Year, Category, Country, Population, Demographics

### 4. **Intelligent Matching**
- Nearest food listings based on urgency
- Automatic sorting by expiry time
- Location-based recommendations

### 5. **Data Visualization**
- 📊 Waste by category, country, and time trends
- 💰 Economic loss analysis
- 🎯 Impact dashboard with real-time metrics

### 6. **Impact Tracking**
- Total food saved (kg)
- Number of people served
- Waste reduction percentage

### 7. **SDG Alignment**
- **SDG 2: Zero Hunger** 🍽️
- **SDG 12: Responsible Consumption & Production** ♻️

## 📊 Dataset

The application uses a **Global Food Wastage Dataset** with:
- **200+ records** from 20+ countries
- **Time period:** 2018-2024
- **Categories:** 8 food types (Fruits, Meat, Dairy, Grains, Bakery, Prepared, Beverages, Frozen)
- **Metrics:** Waste volume, economic loss, per capita data, household waste %

## 🛠️ Technical Stack

```
✅ Python 3.8+
✅ Streamlit             (Web UI)
✅ Pandas & NumPy        (Data Processing)
✅ Scikit-learn          (ML Model)
✅ Plotly & Matplotlib   (Visualization)
✅ CSV Storage           (Data Persistence)
```

## 📋 Installation & Setup

### Prerequisites
```bash
Python 3.8 or higher
pip (Python package manager)
```

### Step 1: Clone or Download
```bash
# Navigate to project directory
cd "FoodLink AI"
```

### Step 2: Install Dependencies
```bash
pip install streamlit pandas numpy scikit-learn plotly matplotlib
```

### Step 3: Ensure Dataset
Make sure `global_food_wastage_dataset.csv` is in the project directory.

### Step 4: Run the Application
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 🎮 How to Use

### For Donors 👨‍🍳
1. **Select "Donor Portal"** on home page
2. **Click "Add Food Donation"**
3. **Fill details:**
   - Food type (Fruits, Meat, Dairy, etc.)
   - Quantity (kg or number of meals)
   - Expiry time (hours remaining)
   - Location
4. **Submit** - Food is now visible to receivers
5. **Track** in "My Donations" and view "Analytics"

### For Receivers 🤝
1. **Select "Receiver Portal"** on home page
2. **Find Food** by entering your location
3. **Browse Available Listings** sorted by urgency
4. **Accept Food** - Receive pickup details automatically
5. **Track Requests** in "My Requests"

### Data Insights 📊
- View global food waste trends
- Explore waste by category, country, time
- Understand economic impact
- Use ML predictions for planning

## 📈 ML Model Details

### Model: Linear Regression
**Purpose:** Predict food waste quantity based on historical data

**Features Used:**
- Year (temporal trend)
- Food Category (encoded)
- Country (encoded)
- Population (economic factor)
- Household Waste % (behavioral metric)

**Target Variable:** Total Waste (Tons)

**Usage:** Helps donors forecast surplus and optimize procurement

## 🌍 Environmental Impact

### How FoodLink AI Saves the Planet

| Metric | Impact |
|--------|--------|
| 🌱 **Land Saved** | Reduces agricultural pressure through waste reduction |
| 💧 **Water Saved** | 1 kg food = 1000L water; waste reduction = water conservation |
| 🌍 **Carbon Reduced** | Prevents decomposition methane emissions |
| 🍽️ **Hunger Reduced** | Directs waste to those in need |
| 💰 **Economic Value** | Recovers value from surplus |

## 📱 Screenshots

**Home Page:** Global waste insights & SDG alignment  
**Donor Portal:** Easy food listing & donation tracking  
**Receiver Portal:** Smart matching & location-based search  
**Analytics Dashboard:** Real-time impact metrics  

## 🔄 Data Flow

```
Donor adds food 
    ↓
ML Model predicts waste trends
    ↓
System creates smart listings
    ↓
Receiver searches by location/urgency
    ↓
Automated matching algorithm
    ↓
Receiver accepts food
    ↓
Impact metrics updated
    ↓
Waste is prevented! 🎉
```

## 🎯 Future Enhancements

- [ ] Mobile app integration
- [ ] SMS/Email notifications
- [ ] Payment gateway for donations
- [ ] Federated ML (privacy-preserving)
- [ ] IoT integration (temperature sensors)
- [ ] Blockchain for transparency
- [ ] Multi-language support
- [ ] Advanced ML models (XGBoost, neural networks)

## 🙏 Acknowledgments

- **Dataset:** Global Food Waste Dataset (Kaggle)
- **Libraries:** Streamlit, Scikit-learn, Plotly communities
- **SDGs:** United Nations Sustainable Development Goals
- **Mission:** Inspired by food rescue organizations worldwide

---

## 🌱 Join the Movement!

Every meal saved is:
- ✅ One person fed
- ✅ One meal's CO₂ emissions prevented
- ✅ One step towards Zero Hunger (SDG 2)
- ✅ One act of responsible consumption (SDG 12)

**Together, we can feed the hungry and save the planet! 🌍💚**

