import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# Set page config
st.set_page_config(
    page_title="Advanced Customer Segmentation",
    page_icon="📊",
    layout="wide"
)

# Load saved models and data
kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")
features_used = joblib.load("features.pkl")

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stTitle {
        color: #2c3e50;
        font-size: 3rem !important;
    }
    .stSubheader {
        color: #34495e;
    }
    </style>
    """, unsafe_allow_html=True)

# Header
st.title("🎯 Advanced Customer Segmentation Dashboard")

st.markdown("""
    This advanced analytics tool uses machine learning to segment customers based on their:
    - 📅 Purchase Recency, Frequency, and Monetary Value (RFM)
    - 👥 Demographics and Family Structure
    - 🛒 Shopping Behavior and Preferences
    - 📈 Campaign Response Patterns
""")

# Sidebar configuration
st.sidebar.header("📊 Customer Profile Input")
st.sidebar.markdown("---")

def user_input():
    with st.sidebar:
        # Demographics Section
        st.subheader("👤 Demographics")
        age = st.slider("Age", 18, 80, 35, help="Customer's age in years")
        income = st.number_input("Annual Income ($)", 1000, 200000, 50000, help="Annual household income")
        children = st.slider("Number of Children", 0, 5, 0, help="Number of children in household")
        
        st.markdown("---")
        # Purchase Behavior
        st.subheader("🛒 Purchase Behavior")
        total_purchases = st.number_input("Total Number of Purchases", 0, 100, 10, help="Total number of purchases made")
        total_spent = st.number_input("Total Amount Spent ($)", 0, 50000, 500, help="Total amount spent by customer")
        days_since_purchase = st.slider("Days Since Last Purchase", 0, 365, 50, help="Days since customer's last purchase")

    data = pd.DataFrame({
        "Age": [age],
        "Income": [income],
        "Children": [children],
        "Recency": [days_since_purchase],
        "Frequency": [total_purchases],
        "Monetary": [total_spent]
    })
    return data

# Main content area
col1, col2 = st.columns([2, 1])

input_df = user_input()

# Scale input and predict
scaled = scaler.transform(input_df[features_used])
cluster = kmeans.predict(scaled)[0]

# Define cluster profiles and colors
cluster_profiles = {
    0: {
        "name": "Budget Conscious Customers",
        "color": "#FF9999",
        "description": "Price-sensitive customers who make frequent small purchases",
        "recommendations": [
            "Offer budget-friendly product bundles",
            "Provide loyalty rewards for frequent purchases",
            "Send targeted promotions for essential items"
        ]
    },
    1: {
        "name": "Loyal High-Value Customers",
        "color": "#99FF99",
        "description": "High-income customers who regularly buy premium products",
        "recommendations": [
            "Exclusive early access to new products",
            "VIP customer service treatment",
            "Premium product recommendations"
        ]
    },
    2: {
        "name": "Mid-Tier Regular Shoppers",
        "color": "#9999FF",
        "description": "Consistent shoppers with moderate spending",
        "recommendations": [
            "Mix of premium and value products",
            "Family-oriented promotions",
            "Seasonal discount offers"
        ]
    },
    3: {
        "name": "Premium Occasional Buyers",
        "color": "#FFFF99",
        "description": "High-value but infrequent purchasers",
        "recommendations": [
            "Re-engagement campaigns",
            "Premium product showcases",
            "Special occasion promotions"
        ]
    }
}

# Display results in main area
with col1:
    st.subheader("🎯 Customer Segment Analysis")
    
    # Create gauge chart for customer value
    monetary_percentile = min(input_df['Monetary'].iloc[0] / 5000, 1)
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=monetary_percentile * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Customer Value Score"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': cluster_profiles[cluster]["color"]},
            'steps': [
                {'range': [0, 33], 'color': "lightgray"},
                {'range': [33, 66], 'color': "gray"},
                {'range': [66, 100], 'color': "darkgray"}
            ]
        }
    ))
    st.plotly_chart(fig_gauge)

    # Cluster Information
    st.markdown(f"""
    ### 📊 Segment Profile: {cluster_profiles[cluster]["name"]}
    
    _{cluster_profiles[cluster]["description"]}_
    
    #### 🎯 Recommended Actions:
    """)
    
    for rec in cluster_profiles[cluster]["recommendations"]:
        st.markdown(f"- {rec}")

with col2:
    st.subheader("📈 Key Metrics")
    
    # Create metrics display
    avg_order_value = input_df['Monetary'].iloc[0] / max(input_df['Frequency'].iloc[0], 1)
    metrics = {
        "Total Spend": f"${input_df['Monetary'].iloc[0]:,.2f}",
        "Purchase Frequency": f"{input_df['Frequency'].iloc[0]:.0f} orders",
        "Avg Order Value": f"${avg_order_value:,.2f}",
        "Days Since Last Purchase": f"{input_df['Recency'].iloc[0]:.0f} days"
    }
    
    for metric, value in metrics.items():
        st.metric(metric, value)

# Feature Importance
st.markdown("---")
st.subheader("📊 Customer Profile Analysis")

# Create radar chart
features_for_radar = [
    'Age', 'Income', 'Children',
    'Recency', 'Frequency', 'Monetary'
]

# Scale values for radar chart
scaled_values = scaler.transform(input_df[features_used])[0]
scaled_values = (scaled_values - scaled_values.min()) / (scaled_values.max() - scaled_values.min())

fig_radar = go.Figure()
fig_radar.add_trace(go.Scatterpolar(
    r=scaled_values,
    theta=features_for_radar,
    fill='toself',
    name='Customer Profile'
))

fig_radar.update_layout(
    polar=dict(
        radialaxis=dict(
            visible=True,
            range=[0, 1]
        )),
    showlegend=False
)

st.plotly_chart(fig_radar)
