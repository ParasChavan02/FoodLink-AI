"""
FoodLink AI - Smart Food Waste Redistribution System
An AI-powered platform connecting food donors with NGOs to reduce food waste
Author: FoodLink AI Team
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import os
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ==================== PAGE CONFIGURATION ====================
st.set_page_config(
    page_title="FoodLink AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM STYLING ====================
st.markdown("""
    <style>
    :root {
        --primary-green: #2d6a4f;
        --secondary-green: #40916c;
        --light-green: #52b788;
        --accent-green: #74c69d;
        --earth-brown: #8b6f47;
        --light-bg: #f1faee;
        --dark-text: #0d2818;
    }
    
    * {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        color: #0d2818;
    }
    
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 50%, #40916c 100%);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1b4332 0%, #2d6a4f 100%);
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #ffffff !important;
    }
    
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span {
        color: #ffffff !important;
    }
    
    [data-testid="stHeader"] {
        background: linear-gradient(90deg, #2d6a4f 0%, #40916c 100%);
    }
    
    [data-testid="stMainBlockContainer"] {
        color: #0d2818;
    }
    
    h1, h2, h3, h4, h5, h6 {
        color: #0d2818 !important;
        font-weight: 700;
    }
    
    p, label, span, div {
        color: #0d2818 !important;
    }
    
    .stMarkdown {
        color: #0d2818;
    }
    
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] span,
    [data-testid="stMarkdownContainer"] a {
        color: #0d2818 !important;
    }
    
    /* Form Elements */
    .stSelectbox, .stNumberInput, .stSlider, .stTextInput, .stTextArea {
        color: #0d2818 !important;
    }
    
    .stSelectbox label, .stNumberInput label, .stSlider label, 
    .stTextInput label, .stTextArea label {
        color: #0d2818 !important;
        font-weight: 600;
    }
    
    /* Selectbox styling */
    [data-baseweb="select"] {
        background-color: #f1faee !important;
    }
    
    [data-baseweb="select"] input {
        color: #0d2818 !important;
        background-color: #f1faee !important;
    }
    
    [data-baseweb="select"] [role="option"] {
        color: #0d2818 !important;
        background-color: #ffffff !important;
    }
    
    [data-baseweb="select"] [role="option"]:hover {
        background-color: #d8f3dc !important;
    }
    
    /* Input field styling */
    input[type="text"], 
    input[type="number"],
    textarea {
        color: #0d2818 !important;
        background-color: #f1faee !important;
        border: 2px solid #40916c !important;
    }
    
    input::placeholder {
        color: #52b788 !important;
    }
    
    textarea {
        color: #0d2818 !important;
    }
    
    textarea::placeholder {
        color: #52b788 !important;
    }
    
    /* Streamlit input elements */
    .st-bs input[type="text"],
    .st-bs input[type="number"] {
        color: #0d2818 !important;
        background-color: #f1faee !important;
    }
    
    .st-bq {
        background-color: #f1faee !important;
    }
    
    /* Slider */
    [data-baseweb="slider"] {
        color: #0d2818 !important;
    }
    
    [data-baseweb="slider"] input {
        color: #0d2818 !important;
    }
    
    /* Dropdown list items */
    [data-baseweb="menu"] {
        background-color: #ffffff !important;
    }
    
    [data-baseweb="menu"] [role="option"] {
        color: #0d2818 !important;
    }
    
    [data-baseweb="menu"] [role="option"]:hover {
        background-color: #d8f3dc !important;
    }
    
    /* Form styling */
    .stForm {
        background-color: rgba(255, 255, 255, 0.05);
        padding: 20px;
        border-radius: 12px;
        border: 2px solid #40916c;
    }
    
    .stForm label {
        color: #0d2818 !important;
        font-weight: 600;
    }
    
    .stFormSubmitButton button {
        background: linear-gradient(90deg, #40916c 0%, #52b788 100%) !important;
        color: white !important;
        font-weight: 600 !important;
    }
    
    .stFormSubmitButton button:hover {
        background: linear-gradient(90deg, #2d6a4f 0%, #40916c 100%) !important;
    }
    
    </style>
""", unsafe_allow_html=True)

# ==================== SESSION STATE INITIALIZATION ====================
if 'user_role' not in st.session_state:
    st.session_state.user_role = None

if 'donations' not in st.session_state:
    st.session_state.donations = []

if 'total_food_saved' not in st.session_state:
    st.session_state.total_food_saved = 0.0

if 'people_served' not in st.session_state:
    st.session_state.people_served = 0

# ==================== DATA LOADING ====================
@st.cache_data
def load_dataset():
    """Load the global food wastage dataset"""
    try:
        df = pd.read_csv('global_food_wastage_dataset.csv')
        return df
    except FileNotFoundError:
        st.error("Dataset not found. Please ensure global_food_wastage_dataset.csv is in the working directory.")
        return None

# ==================== ML MODEL FUNCTIONS ====================
@st.cache_resource
def train_waste_prediction_model(df):
    """Train a Linear Regression model to predict food waste"""
    try:
        # Prepare data
        df_model = df.copy()
        
        # Encode categorical variables
        le_category = LabelEncoder()
        le_country = LabelEncoder()
        df_model['Food_Category_Encoded'] = le_category.fit_transform(df_model['Food Category'])
        df_model['Country_Encoded'] = le_country.fit_transform(df_model['Country'])
        
        # Features and target
        X = df_model[['Year', 'Food_Category_Encoded', 'Country_Encoded', 'Population (Million)', 'Household Waste (%)']]
        y = df_model['Total Waste (Tons)']
        
        # Train model
        model = LinearRegression()
        model.fit(X, y)
        
        return model, le_category, le_country
    except Exception as e:
        st.error(f"Error training model: {e}")
        return None, None, None

def predict_waste(model, le_category, le_country, year, category, country, population, household_waste):
    """Predict food waste for given parameters"""
    try:
        category_encoded = le_category.transform([category])[0]
        country_encoded = le_country.transform([country])[0]
        
        X_pred = np.array([[year, category_encoded, country_encoded, population, household_waste]])
        prediction = model.predict(X_pred)[0]
        
        return max(0, prediction)  # Ensure non-negative prediction
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return 0

# ==================== DONOR FUNCTIONS ====================
def add_food_donation(food_type, quantity, unit, expiry_time, location):
    """Add a new food donation"""
    donation = {
        'id': len(st.session_state.donations) + 1,
        'food_type': food_type,
        'quantity': quantity,
        'unit': unit,
        'expiry_time': expiry_time,
        'location': location,
        'timestamp': datetime.now(),
        'status': 'Available',
        'urgency': 'High' if expiry_time <= 2 else 'Medium' if expiry_time <= 6 else 'Low'
    }
    
    st.session_state.donations.append(donation)
    
    # Update metrics
    if unit == 'kg':
        st.session_state.total_food_saved += quantity
    else:  # meals
        st.session_state.total_food_saved += quantity * 0.3  # ~0.3kg per meal estimate
        st.session_state.people_served += int(quantity)
    
    return donation

# ==================== MATCHING FUNCTIONS ====================
def find_nearest_food(user_location):
    """Find nearest available food donations based on urgency"""
    if not st.session_state.donations:
        return []
    
    donations_df = pd.DataFrame(st.session_state.donations)
    donations_df = donations_df[donations_df['status'] == 'Available'].copy()
    
    # Sort by urgency and expiry time
    urgency_order = {'High': 1, 'Medium': 2, 'Low': 3}
    donations_df['urgency_level'] = donations_df['urgency'].map(urgency_order)
    donations_df = donations_df.sort_values(['urgency_level', 'expiry_time']).reset_index(drop=True)
    
    return donations_df.to_dict('records')

# ==================== VISUALIZATION FUNCTIONS ====================
def plot_waste_by_category(df):
    """Plot food waste by category"""
    category_waste = df.groupby('Food Category')['Total Waste (Tons)'].sum().sort_values(ascending=False)
    
    fig = go.Figure(
        data=[go.Bar(x=category_waste.values, y=category_waste.index, orientation='h',
                     marker=dict(color=category_waste.values, colorscale='Greens'))]
    )
    fig.update_layout(
        title="Food Waste by Category",
        xaxis_title="Total Waste (Tons)",
        yaxis_title="Food Category",
        height=400,
        template="plotly_white"
    )
    return fig

def plot_waste_over_time(df):
    """Plot food waste trends over time"""
    yearly_waste = df.groupby('Year')['Total Waste (Tons)'].sum().reset_index()
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=yearly_waste['Year'], y=yearly_waste['Total Waste (Tons)'],
                            mode='lines+markers', fill='tozeroy',
                            line=dict(color='#667eea', width=3),
                            marker=dict(size=8)))
    fig.update_layout(
        title="Food Waste Trends Over Time",
        xaxis_title="Year",
        yaxis_title="Total Waste (Tons)",
        height=400,
        template="plotly_white",
        hovermode='x unified'
    )
    return fig

def plot_waste_by_country(df, top_n=10):
    """Plot waste by country"""
    country_waste = df.groupby('Country')['Total Waste (Tons)'].sum().nlargest(top_n)
    
    fig = px.bar(
        x=country_waste.values,
        y=country_waste.index,
        orientation='h',
        color=country_waste.values,
        color_continuous_scale='RdYlGn_r',
        title=f"Top {top_n} Countries by Food Waste",
        labels={'x': 'Total Waste (Tons)', 'y': 'Country'}
    )
    fig.update_layout(height=400, template="plotly_white", showlegend=False)
    return fig

def plot_economic_impact(df):
    """Plot economic loss by food category"""
    category_loss = df.groupby('Food Category')['Economic Loss (Million $)'].sum().sort_values(ascending=False)
    
    fig = go.Figure(
        data=[go.Pie(labels=category_loss.index, values=category_loss.values,
                     hole=0.3, marker=dict(colors=px.colors.qualitative.Set3))]
    )
    fig.update_layout(
        title="Economic Loss by Food Category",
        height=400,
        template="plotly_white"
    )
    return fig

# ==================== MAIN APP ====================
def main():
    """Main application function"""
    
    # Header with environmental theme
    st.markdown("""
    <style>
        .header-container {
            background: linear-gradient(135deg, #2d6a4f 0%, #40916c 100%);
            padding: 30px;
            border-radius: 15px;
            text-align: center;
            color: white;
            margin-bottom: 20px;
            box-shadow: 0 6px 20px rgba(45, 106, 79, 0.3);
        }
        .header-title {
            font-size: 3.5rem;
            font-weight: 800;
            margin: 10px 0;
            text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.2);
        }
        .header-subtitle {
            font-size: 1.5rem;
            font-weight: 600;
            margin: 10px 0;
            opacity: 0.95;
        }
        .header-description {
            font-size: 1.1rem;
            font-weight: 500;
            opacity: 0.9;
            font-style: italic;
        }
    </style>
    <div class="header-container">
        <div style="font-size: 4rem; margin-bottom: 10px;">🌱 🍽️ ♻️</div>
        <div class="header-title">FoodLink AI</div>
        <div class="header-subtitle">Smart Food Waste Redistribution System</div>
        <div class="header-description">🌍 Connecting Donors with Receivers to Feed the Needy and Save the Planet 🌍</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    # Sidebar Navigation
    with st.sidebar:
        st.markdown("### 🎯 Navigation")
        
        if st.session_state.user_role is None:
            selected_page = st.radio(
                "Select Your Role:",
                ["🏠 Home", "👨‍🍳 Donor Portal", "🤝 Receiver Portal"],
                key="role_selection"
            )
            
            if selected_page == "👨‍🍳 Donor Portal":
                st.session_state.user_role = "Donor"
                st.rerun()
            elif selected_page == "🤝 Receiver Portal":
                st.session_state.user_role = "Receiver"
                st.rerun()
        else:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"### 👤 Logged in as: **{st.session_state.user_role}**")
            with col2:
                if st.button("🚪 Logout", key="logout_btn"):
                    st.session_state.user_role = None
                    st.session_state.donations = []
                    st.rerun()
            
            st.divider()
            
            if st.session_state.user_role == "Donor":
                selected_page = st.radio(
                    "Donor Menu:",
                    ["📝 Add Food Donation", "📊 My Donations", "🎯 Analytics"],
                    key="donor_menu"
                )
            else:
                selected_page = st.radio(
                    "Receiver Menu:",
                    ["🔍 Find Food", "📋 Available Listings", "👥 My Requests"],
                    key="receiver_menu"
                )
        
        st.divider()
        st.markdown("### 📊 Impact Metrics")
        st.metric("🥘 Food Saved (kg)", f"{st.session_state.total_food_saved:.1f}")
        st.metric("👥 People Served", st.session_state.people_served)
        
        st.divider()
        st.markdown("### 🎯 SDGs Supported")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**SDG 2** 🍽️\nZero Hunger")
        with col2:
            st.markdown("**SDG 12** ♻️\nResponsible Consumption")
    
    # ==================== HOME PAGE ====================
    if st.session_state.user_role is None and 'selected_page' not in locals():
        st.markdown("---")
        
        # Hero Section with environmental theme
        st.markdown("""
        <style>
            .hero-box {
                background: linear-gradient(135deg, #2d6a4f 0%, #40916c 100%);
                color: white;
                padding: 40px;
                border-radius: 15px;
                margin: 20px 0;
                text-align: center;
                box-shadow: 0 6px 20px rgba(45, 106, 79, 0.3);
            }
            .feature-card {
                background: linear-gradient(135deg, #52b788 0%, #74c69d 100%);
                color: white;
                padding: 25px;
                border-radius: 12px;
                text-align: center;
                height: 100%;
                box-shadow: 0 4px 15px rgba(64, 145, 108, 0.2);
                transition: transform 0.3s ease, box-shadow 0.3s ease;
            }
            .feature-card:hover {
                transform: translateY(-5px);
                box-shadow: 0 8px 25px rgba(64, 145, 108, 0.3);
            }
            .feature-icon {
                font-size: 3rem;
                margin-bottom: 10px;
            }
            .problem-section {
                background: linear-gradient(135deg, #d8f3dc 0%, #e8f5e9 100%);
                padding: 30px;
                border-radius: 12px;
                border-left: 5px solid #d62828;
                margin: 20px 0;
            }
            .solution-section {
                background: linear-gradient(135deg, #c7e9c0 0%, #d8f3dc 100%);
                padding: 30px;
                border-radius: 12px;
                border-left: 5px solid #2d6a4f;
                margin: 20px 0;
            }
        </style>
        
        <div class="hero-box">
            <h2 style="font-size: 2.5rem; margin: 0; color: white;">🌍 Welcome to FoodLink AI</h2>
            <p style="font-size: 1.1rem; margin-top: 10px; opacity: 0.95;">Building a Sustainable Future Through Food Redistribution</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Problem Section
        st.markdown("""
        <div class="problem-section">
            <h3 style="color: #d62828; margin-top: 0;">🚨 The Problem We Solve</h3>
            <p style="font-size: 1.1rem; color: #1b4332;">
                <b>Every day, 1/3 of food produced globally is wasted</b> while millions go hungry.
            </p>
            <p style="color: #1b4332;">
                This waste contributes to:
            </p>
            <ul style="color: #1b4332;">
                <li>🌱 <b>10% of global greenhouse gas emissions</b></li>
                <li>💧 <b>Wasting 250 trillion liters of water annually</b></li>
                <li>💰 <b>$1 trillion economic loss yearly</b></li>
                <li>🌍 <b>8% of global land degradation</b></li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        # Solution Section
        st.markdown("""
        <div class="solution-section">
            <h3 style="color: #2d6a4f; margin-top: 0;">✅ Our Solution</h3>
            <p style="font-size: 1.1rem; color: #1b4332;">
                FoodLink AI connects surplus food from <b>donors (restaurants, hostels, mess)</b> directly to 
                <b>receivers (NGOs, volunteers)</b> through intelligent matching and AI predictions.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Key Features
        st.markdown("### 🎯 Key Features", help="How FoodLink AI works")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            <div class="feature-card">
                <div class="feature-icon">🤖</div>
                <h3 style="margin-top: 0; color: white;">Smart Matching</h3>
                <p>AI-powered system to match food donors with nearest receivers based on urgency and location</p>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown("""
            <div class="feature-card">
                <div class="feature-icon">📊</div>
                <h3 style="margin-top: 0; color: white;">Predictive Analytics</h3>
                <p>ML predicts food waste patterns to help donors reduce surplus production</p>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown("""
            <div class="feature-card">
                <div class="feature-icon">⚡</div>
                <h3 style="margin-top: 0; color: white;">Real-time Alerts</h3>
                <p>Instant notifications for new food and urgent requests ensuring timely delivery</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.divider()
        
        # Data Overview with environmental context
        st.markdown("""
        <style>
            .data-overview {
                background: linear-gradient(135deg, #2d6a4f 0%, #40916c 100%);
                color: white;
                padding: 20px;
                border-radius: 12px;
                margin: 20px 0;
            }
            .data-overview h3 {
                color: white;
                margin-top: 0;
            }
        </style>
        <div class="data-overview">
            <h3>📊 Understanding Global Food Waste</h3>
            <p>Our dataset analyzes food wastage patterns across countries, categories, and years to help predict and prevent waste.</p>
        </div>
        """, unsafe_allow_html=True)
        
        df = load_dataset()
        if df is not None:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("📊 Total Records", len(df), help="Data points analyzed")
            with col2:
                st.metric("🌎 Countries", df['Country'].nunique(), help="Geographic coverage")
            with col3:
                st.metric("🍕 Categories", df['Food Category'].nunique(), help="Food types tracked")
            with col4:
                st.metric("📅 Years Covered", f"{df['Year'].min()}-{df['Year'].max()}", help="Time period")
            
            st.divider()
            st.markdown("### 🔍 Global Waste Insights", help="Data visualizations showing waste patterns")
            
            tabs = st.tabs(["📊 Waste by Category", "📈 Trends Over Time", "🌍 Top Countries", "💰 Economic Impact"])
            
            with tabs[0]:
                fig = plot_waste_by_category(df)
                st.plotly_chart(fig, use_container_width=True)
            
            with tabs[1]:
                fig = plot_waste_over_time(df)
                st.plotly_chart(fig, use_container_width=True)
            
            with tabs[2]:
                fig = plot_waste_by_country(df, top_n=10)
                st.plotly_chart(fig, use_container_width=True)
            
            with tabs[3]:
                fig = plot_economic_impact(df)
                st.plotly_chart(fig, use_container_width=True)
        
        st.divider()
        
        st.markdown("""
        <style>
            .cta-container {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 20px;
                margin: 20px 0;
            }
            .cta-card {
                padding: 30px;
                border-radius: 12px;
                text-align: center;
                box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
                transition: transform 0.3s ease;
            }
            .cta-card:hover {
                transform: translateY(-5px);
            }
            .donor-cta {
                background: linear-gradient(135deg, #a8dadc 0%, #c7e9c0 100%);
                border: 2px solid #40916c;
            }
            .receiver-cta {
                background: linear-gradient(135deg, #c7e9c0 0%, #d8f3dc 100%);
                border: 2px solid #2d6a4f;
            }
            .cta-icon {
                font-size: 3rem;
                margin-bottom: 10px;
            }
            .cta-title {
                font-size: 1.5rem;
                font-weight: 700;
                color: #1b4332;
                margin: 10px 0;
            }
            .cta-text {
                font-size: 1rem;
                color: #1b4332;
                margin: 10px 0;
            }
        </style>
        
        <div class="cta-container">
            <div class="cta-card donor-cta">
                <div class="cta-icon">👨‍🍳</div>
                <div class="cta-title">Are you a Donor?</div>
                <div class="cta-text">Have surplus food? Register as a donor and help reduce food waste while helping those in need!</div>
            </div>
            <div class="cta-card receiver-cta">
                <div class="cta-icon">🤝</div>
                <div class="cta-title">Are you a Receiver?</div>
                <div class="cta-text">Looking to help? Join as a receiver NGO/volunteer to connect people in need with available food.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # ==================== DONOR PORTAL ====================
    elif st.session_state.user_role == "Donor":
        if selected_page == "📝 Add Food Donation":
            st.markdown("## 📝 Add Food Donation")
            st.markdown("Share your surplus food and help reduce waste! 🌱")
            
            with st.form("donation_form", clear_on_submit=True):
                col1, col2 = st.columns(2)
                
                with col1:
                    food_type = st.selectbox(
                        "🍕 Food Type",
                        ["Fruits & Vegetables", "Meat & Seafood", "Dairy Products", 
                         "Grains & Cereals", "Bakery Items", "Prepared Food", 
                         "Beverages", "Frozen Food", "Other"]
                    )
                    quantity = st.number_input("📦 Quantity", min_value=1.0, step=0.5)
                
                with col2:
                    unit = st.selectbox("📏 Unit", ["kg", "meals"])
                    expiry_time = st.slider("⏰ Hours until Expiry", min_value=1, max_value=48, value=24)
                
                location = st.text_input("📍 Location/Address", placeholder="e.g., Downtown Restaurant, Mumbai")
                description = st.text_area("📝 Description (Optional)", placeholder="Additional details about the food...")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    submitted = st.form_submit_button("✅ Submit Donation", use_container_width=True)
                
                if submitted:
                    if food_type and quantity > 0 and location:
                        donation = add_food_donation(food_type, quantity, unit, expiry_time, location)
                        
                        st.markdown("""
                        <div class="success-alert">
                        ✅ <b>Success!</b> Your food donation has been listed and is now visible to receivers!
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.success(f"🎉 Thank you for donating {quantity} {unit} of {food_type}!")
                        st.balloons()
                    else:
                        st.error("Please fill all required fields!")
        
        elif selected_page == "📊 My Donations":
            st.markdown("## 📊 My Donations")
            
            if st.session_state.donations:
                donations_df = pd.DataFrame(st.session_state.donations)
                
                # Status filter
                status_filter = st.selectbox("Filter by Status", ["All", "Available", "Accepted"])
                
                if status_filter != "All":
                    donations_df = donations_df[donations_df['status'] == status_filter]
                
                # Display donations
                for idx, donation in donations_df.iterrows():
                    cols = st.columns([4, 1, 1])
                    
                    with cols[0]:
                        urgency_emoji = "🔴" if donation['urgency'] == "High" else "🟡" if donation['urgency'] == "Medium" else "🟢"
                        st.markdown(f"""
                        ### {urgency_emoji} {donation['food_type']}
                        - **Quantity:** {donation['quantity']} {donation['unit']}
                        - **Location:** {donation['location']}
                        - **Expires in:** {donation['expiry_time']} hours
                        - **Status:** {donation['status']}
                        - **Added:** {donation['timestamp'].strftime('%Y-%m-%d %H:%M')}
                        """)
                    
                    with cols[1]:
                        if st.button("📊 View", key=f"view_{idx}"):
                            st.info(f"Donation ID: {donation['id']}")
                    
                    with cols[2]:
                        if st.button("✏️ Edit", key=f"edit_{idx}"):
                            st.warning("Edit feature coming soon!")
                    
                    st.divider()
            else:
                st.info("💡 No donations added yet. Start by adding your first food donation!")
        
        elif selected_page == "🎯 Analytics":
            st.markdown("## 🎯 Donation Analytics")
            
            if st.session_state.donations:
                donations_df = pd.DataFrame(st.session_state.donations)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("📊 Total Donations", len(donations_df))
                with col2:
                    st.metric("✅ Available Items", len(donations_df[donations_df['status'] == 'Available']))
                with col3:
                    st.metric("🤝 Accepted Items", len(donations_df[donations_df['status'] == 'Accepted']))
                
                st.divider()
                
                # Food type distribution
                food_dist = donations_df['food_type'].value_counts()
                fig = px.pie(values=food_dist.values, names=food_dist.index, title="Distribution by Food Type")
                st.plotly_chart(fig, use_container_width=True)
                
                # Urgency distribution
                col1, col2 = st.columns(2)
                with col1:
                    urgency_dist = donations_df['urgency'].value_counts()
                    fig = px.bar(
                        x=urgency_dist.index,
                        y=urgency_dist.values,
                        color=urgency_dist.index,
                        color_discrete_map={'High': '#FF6B6B', 'Medium': '#FFA500', 'Low': '#51CF66'},
                        title="Donations by Urgency"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    # Unit distribution
                    unit_dist = donations_df['unit'].value_counts()
                    fig = px.pie(values=unit_dist.values, names=unit_dist.index, title="Distribution by Unit")
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No donations to analyze yet!")
    
    # ==================== RECEIVER PORTAL ====================
    elif st.session_state.user_role == "Receiver":
        if selected_page == "🔍 Find Food":
            st.markdown("## 🔍 Find Food Near You")
            
            location = st.text_input("📍 Your Location", placeholder="e.g., Mumbai Downtown")
            
            if st.button("🔍 Search Available Food", use_container_width=True):
                if location:
                    available_food = find_nearest_food(location)
                    
                    if available_food:
                        st.success(f"✅ Found {len(available_food)} available food listings!")
                        st.divider()
                        
                        for idx, food in enumerate(available_food):
                            cols = st.columns([4, 1, 1])
                            
                            with cols[0]:
                                urgency_emoji = "🔴" if food['urgency'] == "High" else "🟡" if food['urgency'] == "Medium" else "🟢"
                                st.markdown(f"""
                                ### {urgency_emoji} {food['food_type']}
                                - **Quantity:** {food['quantity']} {food['unit']}
                                - **Location:** {food['location']}
                                - **⏰ Expires in:** {food['expiry_time']} hours
                                - **Status:** {food['status']}
                                """)
                            
                            with cols[1]:
                                if st.button("ℹ️ Details", key=f"detail_{idx}"):
                                    st.info(f"Donation ID: {food['id']}")
                            
                            with cols[2]:
                                if st.button("✅ Accept", key=f"accept_{idx}"):
                                    # Find and update the donation
                                    for i, donation in enumerate(st.session_state.donations):
                                        if donation['id'] == food['id']:
                                            st.session_state.donations[i]['status'] = 'Accepted'
                                    st.success("🎉 Food accepted! You will receive pickup details soon.")
                                    st.rerun()
                            
                            st.divider()
                    else:
                        st.info("🔍 No food listings available for your location yet. Check back soon!")
                else:
                    st.warning("Please enter your location to search!")
        
        elif selected_page == "📋 Available Listings":
            st.markdown("## 📋 All Available Listings")
            
            if st.session_state.donations:
                donations_df = pd.DataFrame(st.session_state.donations)
                available_df = donations_df[donations_df['status'] == 'Available']
                
                if len(available_df) > 0:
                    # Sort by urgency
                    urgency_order = {'High': 1, 'Medium': 2, 'Low': 3}
                    available_df = available_df.copy()
                    available_df['urgency_level'] = available_df['urgency'].map(urgency_order)
                    available_df = available_df.sort_values('urgency_level')
                    
                    st.markdown(f"### 🎯 {len(available_df)} Food Items Available")
                    st.divider()
                    
                    for idx, (_, food) in enumerate(available_df.iterrows()):
                        with st.container():
                            cols = st.columns([1, 4, 1, 1])
                            
                            urgency_emoji = "🔴" if food['urgency'] == "High" else "🟡" if food['urgency'] == "Medium" else "🟢"
                            
                            with cols[0]:
                                st.markdown(urgency_emoji)
                            
                            with cols[1]:
                                st.markdown(f"""
                                **{food['food_type']}** | {food['quantity']} {food['unit']}
                                
                                📍 {food['location']} | ⏰ {food['expiry_time']}h remaining
                                """)
                            
                            with cols[2]:
                                if st.button("📊", key=f"info_{idx}", help="View details"):
                                    st.info(f"ID: {int(food['id'])}")
                            
                            with cols[3]:
                                if st.button("✅ Accept", key=f"accept_list_{idx}"):
                                    for i, donation in enumerate(st.session_state.donations):
                                        if donation['id'] == food['id']:
                                            st.session_state.donations[i]['status'] = 'Accepted'
                                    st.success("✅ Food accepted!")
                                    st.rerun()
                            
                            st.divider()
                else:
                    st.info("📭 No food items available right now. Check back later!")
            else:
                st.info("📭 No food donations available yet. Check back soon!")
        
        elif selected_page == "👥 My Requests":
            st.markdown("## 👥 My Requests")
            
            if st.session_state.donations:
                donations_df = pd.DataFrame(st.session_state.donations)
                accepted_df = donations_df[donations_df['status'] == 'Accepted']
                
                if len(accepted_df) > 0:
                    st.success(f"✅ You have {len(accepted_df)} accepted request(s)")
                    st.divider()
                    
                    for idx, (_, food) in enumerate(accepted_df.iterrows()):
                        st.markdown(f"""
                        ### 🎉 {food['food_type']}
                        - **Quantity:** {food['quantity']} {food['unit']}
                        - **Location:** {food['location']}
                        - **Pickup Time:** {food['expiry_time']} hours from now
                        - **Status:** {food['status']}
                        """)
                        st.info("📞 You will receive contact details via SMS/Email shortly!")
                        st.divider()
                else:
                    st.info("👥 You haven't accepted any food requests yet. Browse available listings!")
            else:
                st.info("👥 No requests yet!")
    
    # ==================== FOOTER ====================
    st.divider()
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### 🍽️ SDG 2 - Zero Hunger
        <p style="color: #0d2818; font-size: 1rem;">Help eliminate hunger by reducing food waste and ensuring nutritious food reaches those in need.</p>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        ### ♻️ SDG 12 - Responsible Consumption
        <p style="color: #0d2818; font-size: 1rem;">Join us in building sustainable patterns of consumption and production for a better future.</p>
        """, unsafe_allow_html=True)
    
    st.divider()
    
    st.markdown("""
    <div style='text-align: center; padding: 20px;'>
        <h3 style='color: #0d2818; margin-bottom: 10px;'>🌱 FoodLink AI © 2026</h3>
        <p style='color: #0d2818; font-size: 1rem;'><b>Powered by Machine Learning | Building a Sustainable Food System</b></p>
        <p style='color: #0d2818; font-size: 0.95rem;'>Every meal saved = One person fed 🍽️ | One carbon footprint reduced 🌱 | One step towards SDG achievement 🎯</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
