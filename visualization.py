"""
Visualization Module:
Generates interactive Plotly dashboards and charts:
1. Destination K-Means Clusters Scatter Plot
2. Budget Allocation Donut Chart
3. Cost vs. Tourist Rating Scatter Plot
4. Popular Destinations Bar Chart
5. User vs. Destination Interest Radar/Polar Chart
6. Activity Category Distribution
"""
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from typing import Dict, Any, List

import config

# Color palette for modern travel dashboard
TRAVEL_PALETTE = ["#2563eb", "#10b981", "#f59e0b", "#ec4899", "#8b5cf6", "#06b6d4", "#f97316"]

def plot_destination_clusters(destinations_df: pd.DataFrame) -> go.Figure:
    """
    Generates interactive 2D scatter plot showing K-Means clusters of destinations
    using Average Cost per Day vs. Tourist Rating with cluster coloring.
    """
    fig = px.scatter(
        destinations_df,
        x="avg_cost_per_day",
        y="tourist_rating",
        color="cluster_name",
        size="popularity_score",
        hover_name="destination_name",
        hover_data=["state", "cluster_name", "avg_cost_per_day", "tourist_rating"],
        text="destination_name",
        title="<b>Machine Learning Destination Clusters (K-Means)</b>",
        labels={
            "avg_cost_per_day": "Estimated Cost per Day (₹)",
            "tourist_rating": "Tourist Rating (1 - 5)",
            "cluster_name": "ML Cluster Profile",
            "popularity_score": "Popularity"
        },
        template="plotly_white",
        color_discrete_sequence=TRAVEL_PALETTE
    )
    fig.update_traces(
        textposition="top center",
        marker=dict(line=dict(width=1.5, color="DarkSlateGrey"), opacity=0.88)
    )
    fig.update_layout(
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
        margin=dict(l=40, r=40, t=50, b=80)
    )
    return fig

def plot_budget_donut(budget_breakdown: Dict[str, float], total_budget: float) -> go.Figure:
    """
    Plots a modern donut chart for the 5-category budget breakdown.
    """
    categories = list(budget_breakdown.keys())
    values = list(budget_breakdown.values())

    fig = go.Figure(data=[go.Pie(
        labels=categories,
        values=values,
        hole=0.56,
        textinfo="label+percent",
        insidetextorientation="radial",
        marker=dict(colors=TRAVEL_PALETTE[:len(categories)])
    )])

    total_expenditure = sum(values)

    fig.update_layout(
        title=f"<b>Trip Budget Allocation (Total: ₹{total_expenditure:,.0f})</b>",
        annotations=[dict(text=f"₹{total_expenditure:,.0f}", x=0.5, y=0.5, font_size=18, showarrow=False, font_family="Arial")],
        template="plotly_white",
        height=380,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    return fig

def plot_cost_vs_rating(destinations_df: pd.DataFrame) -> go.Figure:
    """
    Scatter plot of destination cost vs rating with popularity sizing.
    """
    fig = px.scatter(
        destinations_df,
        x="avg_cost_per_day",
        y="tourist_rating",
        size="popularity_score",
        color="state",
        hover_name="destination_name",
        title="<b>Daily Cost vs. Tourist Rating</b>",
        labels={
            "avg_cost_per_day": "Daily Cost (₹)",
            "tourist_rating": "Tourist Rating (★)",
            "state": "State"
        },
        template="plotly_white"
    )
    fig.update_layout(height=400, margin=dict(l=30, r=30, t=50, b=30))
    return fig

def plot_popular_destinations(destinations_df: pd.DataFrame) -> go.Figure:
    """
    Bar chart showing top popular destinations.
    """
    top_dest = destinations_df.sort_values(by="popularity_score", ascending=True).tail(10)
    fig = px.bar(
        top_dest,
        x="popularity_score",
        y="destination_name",
        orientation="h",
        color="popularity_score",
        color_continuous_scale="Viridis",
        title="<b>Top 10 Destinations by Traveler Popularity</b>",
        labels={"popularity_score": "Popularity Index (0 - 1.0)", "destination_name": "Destination"},
        template="plotly_white"
    )
    fig.update_layout(height=400, margin=dict(l=30, r=30, t=50, b=30))
    return fig

def plot_interest_radar(destination_row: pd.Series, user_interests: List[str]) -> go.Figure:
    """
    Radar/Polar chart comparing destination's interest profile against user's selections.
    """
    categories = config.INTEREST_CATEGORIES
    dest_values = []
    user_values = []

    score_keys = [
        "nature_score", "adventure_score", "heritage_score", "temple_score",
        "beach_score", "shopping_score", "food_score", "relaxation_score",
        "wildlife_score", "photography_score"
    ]

    for cat, key in zip(categories, score_keys):
        dest_val = float(destination_row.get(key, 0.5)) * 10.0
        dest_values.append(dest_val)
        user_val = 10.0 if cat in user_interests else 3.0
        user_values.append(user_val)

    # Close the radar loop
    radar_cats = categories + [categories[0]]
    dest_values.append(dest_values[0])
    user_values.append(user_values[0])

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=dest_values,
        theta=radar_cats,
        fill="toself",
        name=destination_row.get("destination_name", "Destination"),
        line=dict(color="#2563eb", width=2)
    ))

    fig.add_trace(go.Scatterpolar(
        r=user_values,
        theta=radar_cats,
        fill="toself",
        name="Your Preferences",
        line=dict(color="#10b981", width=2, dash="dot")
    ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
        title=f"<b>Interest Alignment Radar: {destination_row.get('destination_name', '')}</b>",
        template="plotly_white",
        height=400,
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    return fig
