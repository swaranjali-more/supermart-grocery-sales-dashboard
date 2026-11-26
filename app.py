from __future__ import annotations

from pathlib import Path
import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_utils import (
    aggregate_dimension,
    currency,
    indian_number,
    load_csv,
    profit_margin,
)

# -----------------------------------------------------------------------------
# Page setup and design system
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Supermart | Business Performance",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded",
)

BG = "#F6F7F4"
SURFACE = "#FFFFFF"
INK = "#26352E"
MUTED = "#758078"
GREEN = "#315C45"
GREEN_DARK = "#234735"
GREEN_LIGHT = "#EAF1EA"
SAGE = "#8EA995"
GRID = "#E8ECE7"
AMBER = "#B47B37"
RED = "#B45B50"
PALETTE = ["#315C45", "#75977E", "#A8BCA9", "#B78D57", "#7C8C9B", "#C4A36B", "#9EAAA0"]

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp { background: #F6F7F4; color: #26352E; }
      .block-container { max-width: 1480px; padding-top: 1.45rem; padding-bottom: 3rem; }
      [data-testid="stSidebar"] { background: #EEF1EC; border-right: 1px solid #E0E6DF; }
      [data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
      [data-testid="stSidebar"] label, [data-testid="stSidebar"] p { color: #536157; }
      h1, h2, h3 { color: #26352E; letter-spacing: -0.025em; }
      h1, h2 { font-family: 'Manrope', sans-serif; }
      .eyebrow { color: #66806E; font-size: 0.72rem; text-transform: uppercase; letter-spacing: .14em; font-weight: 700; }
      .hero { background: #234735; color: white; border-radius: 18px; padding: 25px 30px; margin-bottom: 20px; border: 1px solid #1E3E2E; }
      .hero-title { font-family: 'Manrope', sans-serif; font-size: clamp(1.65rem, 3vw, 2.35rem); font-weight: 800; letter-spacing: -.04em; margin: 5px 0 4px; color: #FFFFFF; }
      .hero-copy { color: #D7E3D9; font-size: .95rem; margin: 0; max-width: 760px; }
      .hero-meta { color: #D7E3D9; font-size: .78rem; padding-top: 15px; }
      .hero-pill { display: inline-block; border: 1px solid rgba(255,255,255,.24); padding: 5px 10px; border-radius: 20px; font-size: .72rem; color: #E5EEE7; }
      .metric-card { background: #FFFFFF; border: 1px solid #E4E9E3; border-radius: 14px; padding: 16px 18px; min-height: 116px; box-shadow: 0 2px 8px rgba(31,55,39,.025); }
      .metric-label { color: #738077; font-size: .79rem; font-weight: 600; margin-bottom: 9px; }
      .metric-value { color: #26352E; font-family: 'Manrope', sans-serif; font-size: clamp(1.18rem, 2vw, 1.72rem); font-weight: 800; letter-spacing: -.035em; line-height: 1.2; }
      .metric-note { color: #879189; font-size: .72rem; margin-top: 8px; }
      .section-heading { font-family: 'Manrope', sans-serif; color: #26352E; font-size: 1.16rem; font-weight: 800; letter-spacing: -.025em; margin: 1.15rem 0 .15rem; }
      .section-caption { color: #7B867E; font-size: .82rem; margin-bottom: .65rem; }
      .insight { background: #EDF3ED; border: 1px solid #DCE7DC; border-left: 4px solid #668A70; border-radius: 10px; padding: 12px 15px; color: #405448; font-size: .86rem; margin: 8px 0 14px; }
      .caution { background: #F8F1E7; border: 1px solid #EDE1CD; border-left: 4px solid #B78D57; border-radius: 10px; padding: 12px 15px; color: #68543B; font-size: .86rem; margin: 8px 0 14px; }
      .plain-note { color: #7A867D; font-size: .77rem; }
      .stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid #DFE5DE; }
      .stTabs [data-baseweb="tab"] { background: transparent; border-radius: 8px 8px 0 0; padding: 10px 14px; color: #6D796F; font-weight: 600; }
      .stTabs [aria-selected="true"] { color: #315C45 !important; border-bottom: 3px solid #315C45 !important; }
      div[data-testid="stDataFrame"] { border: 1px solid #E2E8E1; border-radius: 10px; overflow: hidden; }
      .stButton button { border-radius: 8px; }
      hr { border-color: #E4E9E3; }
      @media (max-width: 700px) {
        .hero { padding: 20px; }
        .metric-card { min-height: 105px; padding: 13px; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def section_title(title: str, caption: str | None = None) -> None:
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)
    if caption:
        st.markdown(f'<div class="section-caption">{caption}</div>', unsafe_allow_html=True)


def metric_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def style_figure(fig: go.Figure, height: int = 350) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color=INK, size=12),
        margin=dict(l=12, r=18, t=22, b=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
        coloraxis_colorbar=dict(outlinewidth=0),
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(showgrid=False, zeroline=False, linecolor=GRID)
    return fig


def section_divider() -> None:
    st.markdown("<hr style='margin: 1.15rem 0 1.2rem 0;'>", unsafe_allow_html=True)


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def compact_currency(value: float) -> str:
    absolute = abs(value)
    if absolute >= 10_000_000:
        return f"₹{value / 10_000_000:.2f} Cr"
    if absolute >= 100_000:
        return f"₹{value / 100_000:.2f} L"
    return currency(value)


# -----------------------------------------------------------------------------
# Load the bundled dataset or let the user provide a replacement CSV.
# -----------------------------------------------------------------------------
DATA_PATH = Path(__file__).parent / "data" / "supermart_grocery_sales.csv"

with st.sidebar:
    st.markdown("<div class='eyebrow'>SUPERMART ANALYTICS</div>", unsafe_allow_html=True)
    st.markdown("### Business filters")
    st.caption("Filters apply across every dashboard section.")
    uploaded_file = st.file_uploader("Use another sales file", type=["csv"], help="Upload a CSV with the Supermart sales fields to replace the bundled dataset for this session.")

try:
    if uploaded_file is not None:
        df, quality = load_csv(uploaded_file)
        source_label = uploaded_file.name
    else:
        df, quality = load_csv(DATA_PATH)
        source_label = "Supermart Grocery Sales - Retail Analytics Dataset.csv"
except Exception as exc:
    st.error(f"Unable to load the dataset: {exc}")
    st.stop()

min_date = df["Order Date"].min().date()
max_date = df["Order Date"].max().date()

with st.sidebar:
    chosen_dates = st.date_input(
        "Order date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        format="DD/MM/YYYY",
    )
    selected_regions = st.multiselect("Region", sorted(df["Region"].dropna().unique()), default=sorted(df["Region"].dropna().unique()))
    selected_categories = st.multiselect("Category", sorted(df["Category"].dropna().unique()), default=sorted(df["Category"].dropna().unique()))
    selected_cities = st.multiselect("City", sorted(df["City"].dropna().unique()), default=sorted(df["City"].dropna().unique()))
    st.markdown("---")
    st.markdown(f"**Loaded file**  \n`{source_label}`")
    st.caption(f"{indian_number(len(df))} usable records · {len(quality['states'])} state(s) · {len(quality['regions'])} regions")
    st.caption("The dashboard uses the bundled dataset until a replacement CSV is uploaded.")

if isinstance(chosen_dates, (tuple, list)) and len(chosen_dates) == 2:
    start_date, end_date = chosen_dates
else:
    start_date = end_date = chosen_dates

filtered = df[
    df["Order Date"].dt.date.between(start_date, end_date)
    & df["Region"].isin(selected_regions)
    & df["Category"].isin(selected_categories)
    & df["City"].isin(selected_cities)
].copy()

# -----------------------------------------------------------------------------
# Page header and global KPIs
# -----------------------------------------------------------------------------
period_text = f"{start_date.strftime('%d %b %Y')} – {end_date.strftime('%d %b %Y')}"
st.markdown(
    f"""
    <div class="hero">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
        <div class="hero-pill">RETAIL PERFORMANCE · MANAGEMENT VIEW</div>
        <div class="hero-meta">Reporting period: {period_text}</div>
      </div>
      <div class="hero-title">Supermart Business Performance</div>
      <p class="hero-copy">A clear view of sales, profitability, product contribution and geographic performance — built for practical business decisions.</p>
      <div class="hero-meta">Source: {source_label}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered.empty:
    st.warning("No records match the selected filters. Adjust the date range or clear one or more filters in the sidebar.")
    st.stop()

sales_total = float(filtered["Sales"].sum())
profit_total = float(filtered["Profit"].sum())
margin_total = profit_margin(filtered)
transaction_count = int(filtered["Order ID"].nunique())
avg_discount = float(filtered["Discount"].mean())

kpi_cols = st.columns(4, gap="medium")
with kpi_cols[0]:
    metric_card("TOTAL SALES", currency(sales_total), "Sales value in the selected period")
with kpi_cols[1]:
    metric_card("TOTAL PROFIT", currency(profit_total, 2), "Profit earned in the selected period")
with kpi_cols[2]:
    metric_card("PROFIT MARGIN", pct(margin_total, 2), "Total profit ÷ total sales")
with kpi_cols[3]:
    metric_card("TRANSACTIONS", indian_number(transaction_count), f"Average discount: {pct(avg_discount, 2)}")

st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

tab_overview, tab_products, tab_profit, tab_geo, tab_quality = st.tabs(
    ["Overview", "Product performance", "Profit & discounts", "Geography", "Data quality"]
)

# -----------------------------------------------------------------------------
# 1. Overall business performance
# -----------------------------------------------------------------------------
with tab_overview:
    section_title("Sales over time", "Monthly sales totals across the selected period. Hover over the line for the exact value.")
    monthly = (
        filtered.groupby("Month", as_index=False)
        .agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"))
        .sort_values("Month")
    )
    trend = px.line(
        monthly,
        x="Month",
        y="Sales",
        markers=True,
        custom_data=["Profit"],
        color_discrete_sequence=[GREEN],
    )
    trend.update_traces(
        line=dict(width=3),
        marker=dict(size=6, color=GREEN_DARK),
        hovertemplate="%{x|%b %Y}<br>Sales: ₹%{y:,.0f}<br>Profit: ₹%{customdata[0]:,.0f}<extra></extra>",
    )
    trend.update_xaxes(title=None, tickformat="%b<br>%Y", dtick="M3")
    trend.update_yaxes(title="Sales", tickprefix="₹", separatethousands=True)
    style_figure(trend, 340)
    st.plotly_chart(trend, use_container_width=True, config={"displayModeBar": False})

    left, right = st.columns([1, 1], gap="large")
    with left:
        section_title("Sales contribution by category", "Share of total sales within the selected filters.")
        category = aggregate_dimension(filtered, "Category").sort_values("Sales", ascending=False)
        donut = px.pie(
            category,
            names="Category",
            values="Sales",
            hole=0.66,
            color_discrete_sequence=PALETTE,
        )
        donut.update_traces(
            textposition="inside",
            textinfo="percent",
            hovertemplate="%{label}<br>Sales: ₹%{value:,.0f}<br>Share: %{percent}<extra></extra>",
        )
        donut.add_annotation(text=f"{compact_currency(sales_total)}<br><span style='font-size:10px;color:#758078'>TOTAL SALES</span>", showarrow=False, font=dict(size=17, color=INK))
        style_figure(donut, 355)
        donut.update_layout(showlegend=True, legend=dict(orientation="v", x=1.02, y=0.5))
        st.plotly_chart(donut, use_container_width=True, config={"displayModeBar": False})

    with right:
        section_title("Sales by region", "Ranked from highest to lowest sales. Transaction volume is shown on hover.")
        region = aggregate_dimension(filtered, "Region").sort_values("Sales", ascending=True)
        region_chart = px.bar(
            region,
            x="Sales",
            y="Region",
            orientation="h",
            text="Sales",
            color="Sales",
            color_continuous_scale=["#DCE8DD", GREEN],
            hover_data={"Profit": ":,.0f", "Transactions": True, "Profit Margin": ":.1%", "Sales": ":,.0f"},
        )
        region_chart.update_traces(texttemplate="₹%{x:,.0f}", textposition="outside", cliponaxis=False)
        region_chart.update_xaxes(title=None, visible=False)
        region_chart.update_yaxes(title=None)
        region_chart.update_layout(coloraxis_showscale=False)
        style_figure(region_chart, 355)
        st.plotly_chart(region_chart, use_container_width=True, config={"displayModeBar": False})

    region_counts = filtered.groupby("Region")["Order ID"].nunique()
    if "North" in region_counts.index and region_counts["North"] <= 5:
        st.markdown(
            f"<div class='caution'><b>Regional data note:</b> North has only {int(region_counts['North'])} transaction(s) in the selected data. Treat its sales and margin as a very small sample, not as a reliable regional benchmark.</div>",
            unsafe_allow_html=True,
        )

    section_divider()
    best_category = category.sort_values("Sales", ascending=False).iloc[0]
    best_category_profit = category.sort_values("Profit", ascending=False).iloc[0]
    best_region = region.sort_values("Sales", ascending=False).iloc[0]
    st.markdown(
        f"<div class='insight'><b>At a glance:</b> {best_category['Category']} contributes the most sales ({currency(best_category['Sales'])}), while {best_category_profit['Category']} generates the highest category profit ({currency(best_category_profit['Profit'], 2)}). {best_region['Region']} leads regional sales with {currency(best_region['Sales'])}. These leaders can change when filters are applied.</div>",
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# 2. Product and category performance
# -----------------------------------------------------------------------------
with tab_products:
    product_dimension = quality["analysis_product_dimension"]
    section_title(
        "Product and sub-category performance",
        f"This dataset supports analysis at the {product_dimension.lower()} level. Sales and profit margin are evaluated together.",
    )
    product = (
        filtered.groupby(["Category", product_dimension], dropna=False)
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Transactions=("Order ID", "nunique"),
            Average_Discount=("Discount", "mean"),
        )
        .reset_index()
    )
    product["Profit Margin"] = np.where(product["Sales"] != 0, product["Profit"] / product["Sales"], np.nan)
    product = product.rename(columns={product_dimension: "Product Group"})
    median_sales = float(product["Sales"].median())
    median_margin = float(product["Profit Margin"].median())
    product["Performance"] = np.where(
        (product["Sales"] >= median_sales) & (product["Profit Margin"] < median_margin),
        "High sales · lower margin",
        np.where(product["Sales"] >= median_sales, "Higher sales", "Lower sales"),
    )

    left, right = st.columns([0.95, 1.25], gap="large")
    with left:
        section_title("Top 10 by sales", "The largest revenue-generating product groups.")
        top_product = product.nlargest(10, "Sales").sort_values("Sales", ascending=True)
        top_chart = px.bar(
            top_product,
            x="Sales",
            y="Product Group",
            orientation="h",
            text="Sales",
            color="Sales",
            color_continuous_scale=["#DCE8DD", GREEN],
            hover_data={"Profit": ":,.0f", "Profit Margin": ":.1%", "Transactions": True},
        )
        top_chart.update_traces(texttemplate="₹%{x:,.0f}", textposition="outside", cliponaxis=False)
        top_chart.update_xaxes(title=None, visible=False)
        top_chart.update_yaxes(title=None)
        top_chart.update_layout(coloraxis_showscale=False)
        style_figure(top_chart, 440)
        st.plotly_chart(top_chart, use_container_width=True, config={"displayModeBar": False})

    with right:
        section_title("Sales versus profit margin", "Each point represents a product group. Dashed lines mark the median sales and median margin.")
        scatter = px.scatter(
            product,
            x="Sales",
            y="Profit Margin",
            size="Profit",
            color="Category",
            hover_name="Product Group",
            hover_data={"Sales": ":,.0f", "Profit": ":,.0f", "Profit Margin": ":.1%", "Transactions": True},
            color_discrete_sequence=PALETTE,
            size_max=24,
        )
        scatter.add_vline(x=median_sales, line_dash="dash", line_color="#9AA69C", line_width=1)
        scatter.add_hline(y=median_margin, line_dash="dash", line_color="#9AA69C", line_width=1)
        scatter.update_xaxes(title="Sales", tickprefix="₹", separatethousands=True)
        scatter.update_yaxes(title="Profit margin", tickformat=".0%")
        style_figure(scatter, 440)
        st.plotly_chart(scatter, use_container_width=True, config={"displayModeBar": False})

    high_sales_low_margin = product[
        (product["Sales"] >= median_sales) & (product["Profit Margin"] < median_margin)
    ].sort_values("Sales", ascending=False)
    top_product_group = product.sort_values("Sales", ascending=False).iloc[0]
    lowest_margin_group = product.sort_values("Profit Margin", ascending=True).iloc[0]
    st.markdown(
        f"<div class='insight'><b>Product readout:</b> {top_product_group['Product Group']} is the top-selling {product_dimension.lower()} ({currency(top_product_group['Sales'])}). {lowest_margin_group['Product Group']} has the lowest profit margin ({pct(lowest_margin_group['Profit Margin'], 2)}) in the current selection.</div>",
        unsafe_allow_html=True,
    )
    if not high_sales_low_margin.empty:
        st.markdown(
            "<div class='caution'><b>Review candidates:</b> These groups have above-median sales but below-median profit margin in the current selection. They are worth reviewing for pricing, discounting and cost structure; this classification is relative to the selected data.</div>",
            unsafe_allow_html=True,
        )
        review_table = high_sales_low_margin[["Product Group", "Sales", "Profit", "Profit Margin", "Transactions"]].copy()
        review_table["Sales"] = review_table["Sales"].map(lambda x: currency(x))
        review_table["Profit"] = review_table["Profit"].map(lambda x: currency(x, 2))
        review_table["Profit Margin"] = review_table["Profit Margin"].map(lambda x: pct(x, 2))
        st.dataframe(review_table, use_container_width=True, hide_index=True)
    else:
        st.markdown("<div class='insight'>No product groups fall into the high-sales, below-median-margin quadrant for the current filter selection.</div>", unsafe_allow_html=True)

    category_profit = aggregate_dimension(filtered, "Category").sort_values("Profit", ascending=True)
    section_title("Category profit comparison", "Profit totals help distinguish revenue leaders from profit contributors.")
    cat_profit_chart = px.bar(
        category_profit,
        x="Profit",
        y="Category",
        orientation="h",
        text="Profit",
        color="Profit",
        color_continuous_scale=["#DCE8DD", GREEN],
        hover_data={"Sales": ":,.0f", "Profit Margin": ":.1%"},
    )
    cat_profit_chart.update_traces(texttemplate="₹%{x:,.0f}", textposition="outside", cliponaxis=False)
    cat_profit_chart.update_xaxes(title=None, visible=False)
    cat_profit_chart.update_yaxes(title=None)
    cat_profit_chart.update_layout(coloraxis_showscale=False)
    style_figure(cat_profit_chart, 340)
    st.plotly_chart(cat_profit_chart, use_container_width=True, config={"displayModeBar": False})

# -----------------------------------------------------------------------------
# 3. Profit and discount analysis
# -----------------------------------------------------------------------------
with tab_profit:
    section_title("Profitability by category and region", "Compare profit generated by each business segment, not just the amount of sales.")
    cat_profit = aggregate_dimension(filtered, "Category").sort_values("Profit", ascending=True)
    reg_profit = aggregate_dimension(filtered, "Region").sort_values("Profit", ascending=True)
    best_profit_category = cat_profit.iloc[-1]
    best_profit_region = reg_profit.iloc[-1]
    st.markdown(
        f"<div class='insight'><b>Profit leaders:</b> {best_profit_category['Category']} has the highest category profit ({currency(best_profit_category['Profit'], 2)}). {best_profit_region['Region']} has the highest regional profit ({currency(best_profit_region['Profit'], 2)}).</div>",
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2, gap="large")
    with c1:
        section_title("Profit by category")
        fig_cat = px.bar(cat_profit, x="Profit", y="Category", orientation="h", text="Profit", color_discrete_sequence=[GREEN])
        fig_cat.update_traces(texttemplate="₹%{x:,.0f}", textposition="outside", cliponaxis=False)
        fig_cat.update_xaxes(title=None, visible=False)
        fig_cat.update_yaxes(title=None)
        style_figure(fig_cat, 350)
        st.plotly_chart(fig_cat, use_container_width=True, config={"displayModeBar": False})
    with c2:
        section_title("Profit by region")
        fig_region = px.bar(reg_profit, x="Profit", y="Region", orientation="h", text="Profit", color_discrete_sequence=[SAGE])
        fig_region.update_traces(texttemplate="₹%{x:,.0f}", textposition="outside", cliponaxis=False)
        fig_region.update_xaxes(title=None, visible=False)
        fig_region.update_yaxes(title=None)
        style_figure(fig_region, 350)
        st.plotly_chart(fig_region, use_container_width=True, config={"displayModeBar": False})

    section_divider()
    section_title("Profit margin across categories and regions", "The heatmap shows profit as a share of sales for each category-region combination.")
    heat_data = filtered.groupby(["Category", "Region"], as_index=False).agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"))
    heat_data["Margin"] = np.where(heat_data["Sales"] != 0, heat_data["Profit"] / heat_data["Sales"], np.nan)
    heat_pivot = heat_data.pivot(index="Category", columns="Region", values="Margin") * 100
    heat = px.imshow(
        heat_pivot,
        aspect="auto",
        text_auto=".1f",
        color_continuous_scale=["#F1F4EF", "#A8BCA9", GREEN],
        labels={"x": "Region", "y": "Category", "color": "Profit margin (%)"},
    )
    heat.update_traces(hovertemplate="Category: %{y}<br>Region: %{x}<br>Profit margin: %{z:.2f}%<extra></extra>")
    style_figure(heat, 340)
    heat.update_layout(coloraxis_colorbar=dict(title="Margin", ticksuffix="%"))
    st.plotly_chart(heat, use_container_width=True, config={"displayModeBar": False})

    section_divider()
    corr = float(filtered["Discount"].corr(filtered["Profit"])) if filtered["Discount"].nunique() > 1 else np.nan
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>DISCOUNT–PROFIT PEARSON CORRELATION</div><div class='metric-value'>{corr:.3f}</div><div class='metric-note'>A value near 0 indicates little linear association in this selected dataset. Correlation does not establish causation.</div></div>",
        unsafe_allow_html=True,
    )
    section_title("Discount versus profit", "Each dot is one transaction. The fitted line is included to make any linear pattern easier to see.")
    discount_plot = go.Figure()
    discount_plot.add_trace(
        go.Scattergl(
            x=filtered["Discount"],
            y=filtered["Profit"],
            mode="markers",
            name="Transactions",
            marker=dict(size=6, color=GREEN, opacity=0.32),
            text=filtered["Category"],
            customdata=np.column_stack([filtered["Sales"], filtered["Region"]]),
            hovertemplate="Discount: %{x:.0%}<br>Profit: ₹%{y:,.2f}<br>Sales: ₹%{customdata[0]:,.0f}<br>Region: %{customdata[1]}<br>Category: %{text}<extra></extra>",
        )
    )
    if filtered["Discount"].nunique() > 1:
        slope, intercept = np.polyfit(filtered["Discount"].to_numpy(), filtered["Profit"].to_numpy(), 1)
        xs = np.linspace(filtered["Discount"].min(), filtered["Discount"].max(), 60)
        discount_plot.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines", name="Linear fit", line=dict(color=AMBER, width=2, dash="dash")))
    discount_plot.update_xaxes(title="Discount rate", tickformat=".0%")
    discount_plot.update_yaxes(title="Profit per transaction", tickprefix="₹")
    style_figure(discount_plot, 390)
    st.plotly_chart(discount_plot, use_container_width=True, config={"displayModeBar": False})

    # Discount bands make the average-profit comparison easier to scan.
    discount_edges = [-0.001, 0.15, 0.20, 0.25, 0.30, 1.0]
    discount_labels = ["≤15%", "15–20%", "20–25%", "25–30%", ">30%"]
    band_frame = filtered.copy()
    band_frame["Discount Band"] = pd.cut(
        band_frame["Discount"], bins=discount_edges, labels=discount_labels, include_lowest=True, right=True
    )
    band_summary = (
        band_frame.groupby("Discount Band", observed=False)
        .agg(Average_Profit=("Profit", "mean"), Transactions=("Order ID", "nunique"))
        .reset_index()
        .dropna(subset=["Average_Profit"])
    )
    section_title("Average profit by discount band", "Use the transaction count alongside the average; bands with fewer records are less stable.")
    band_chart = px.bar(
        band_summary,
        x="Discount Band",
        y="Average_Profit",
        text="Average_Profit",
        color_discrete_sequence=[SAGE],
        hover_data={"Transactions": True},
    )
    band_chart.update_traces(texttemplate="₹%{y:,.0f}", textposition="outside", cliponaxis=False)
    band_chart.update_xaxes(title="Discount band")
    band_chart.update_yaxes(title="Average profit", tickprefix="₹")
    style_figure(band_chart, 320)
    st.plotly_chart(band_chart, use_container_width=True, config={"displayModeBar": False})

    if pd.notna(corr) and abs(corr) < 0.1:
        st.markdown("<div class='insight'><b>What this suggests:</b> Discount and transaction profit have a very weak linear relationship in the selected records. This dataset alone does not show that larger discounts consistently lead to lower profit. A causal pricing decision would need cost, quantity and margin context.</div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 4. Geographic performance
# -----------------------------------------------------------------------------
with tab_geo:
    unique_states = sorted(filtered["State"].dropna().astype(str).unique())
    if len(unique_states) == 1:
        st.markdown(
            f"<div class='caution'><b>Geographic coverage:</b> The current dataset contains only {unique_states[0]}. It cannot identify the best-performing state or compare state-level performance. This section therefore focuses on regions and cities within the available state.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<div class='insight'><b>Geographic coverage:</b> {len(unique_states)} states are represented in the selected records. State and city comparisons are available below.</div>",
            unsafe_allow_html=True,
        )

    city = aggregate_dimension(filtered, "City")
    city = city.sort_values("Sales", ascending=False)
    city_median_sales = float(city["Sales"].median())
    city_median_margin = float(city["Profit Margin"].median())
    city["Performance"] = np.where(
        (city["Sales"] >= city_median_sales) & (city["Profit Margin"] < city_median_margin),
        "High sales · lower margin",
        "Other locations",
    )

    left, right = st.columns([1, 1.2], gap="large")
    with left:
        section_title("Top cities by sales", "The ten highest-sales cities in the selected period.")
        top_city = city.nlargest(10, "Sales").sort_values("Sales", ascending=True)
        city_bar = px.bar(
            top_city,
            x="Sales",
            y="City",
            orientation="h",
            text="Sales",
            color="Sales",
            color_continuous_scale=["#DCE8DD", GREEN],
            hover_data={"Profit": ":,.0f", "Profit Margin": ":.1%", "Transactions": True},
        )
        city_bar.update_traces(texttemplate="₹%{x:,.0f}", textposition="outside", cliponaxis=False)
        city_bar.update_xaxes(title=None, visible=False)
        city_bar.update_yaxes(title=None)
        city_bar.update_layout(coloraxis_showscale=False)
        style_figure(city_bar, 430)
        st.plotly_chart(city_bar, use_container_width=True, config={"displayModeBar": False})

    with right:
        section_title("City sales versus profit margin", "Cities in the upper-left performance quadrant are worth reviewing: high sales with below-median margin.")
        city_scatter = px.scatter(
            city,
            x="Sales",
            y="Profit Margin",
            size="Profit",
            color="Performance",
            color_discrete_map={"High sales · lower margin": AMBER, "Other locations": GREEN},
            hover_name="City",
            hover_data={"Sales": ":,.0f", "Profit": ":,.0f", "Profit Margin": ":.1%", "Transactions": True},
            size_max=25,
        )
        city_scatter.add_vline(x=city_median_sales, line_dash="dash", line_color="#9AA69C", line_width=1)
        city_scatter.add_hline(y=city_median_margin, line_dash="dash", line_color="#9AA69C", line_width=1)
        city_scatter.update_xaxes(title="Sales", tickprefix="₹", separatethousands=True)
        city_scatter.update_yaxes(title="Profit margin", tickformat=".0%")
        style_figure(city_scatter, 430)
        st.plotly_chart(city_scatter, use_container_width=True, config={"displayModeBar": False})

    top_city_row = city.iloc[0]
    st.markdown(
        f"<div class='insight'><b>City leader:</b> {top_city_row['City']} generates the highest sales in the current selection ({currency(top_city_row['Sales'])}). City profitability is compared separately above so a high sales total is not mistaken for the strongest margin.</div>",
        unsafe_allow_html=True,
    )
    city_review = city[
        (city["Sales"] >= city_median_sales) & (city["Profit Margin"] < city_median_margin)
    ].sort_values("Sales", ascending=False)
    if not city_review.empty:
        section_title("Locations to review", "High-sales cities with a below-median profit margin in the current selection.")
        review = city_review[["City", "Sales", "Profit", "Profit Margin", "Transactions"]].copy()
        review["Sales"] = review["Sales"].map(lambda x: currency(x))
        review["Profit"] = review["Profit"].map(lambda x: currency(x, 2))
        review["Profit Margin"] = review["Profit Margin"].map(lambda x: pct(x, 2))
        st.dataframe(review, use_container_width=True, hide_index=True)
    else:
        st.markdown("<div class='insight'>No city falls into the high-sales, below-median-margin quadrant for the current filter selection.</div>", unsafe_allow_html=True)

    if len(unique_states) > 1:
        section_title("Sales by state", "State comparison is shown because more than one state is represented in the current selection.")
        state = aggregate_dimension(filtered, "State").sort_values("Sales", ascending=True)
        state_chart = px.bar(state, x="Sales", y="State", orientation="h", text="Sales", color_discrete_sequence=[GREEN])
        state_chart.update_traces(texttemplate="₹%{x:,.0f}", textposition="outside", cliponaxis=False)
        state_chart.update_xaxes(title=None, visible=False)
        state_chart.update_yaxes(title=None)
        style_figure(state_chart, 320)
        st.plotly_chart(state_chart, use_container_width=True, config={"displayModeBar": False})

# -----------------------------------------------------------------------------
# 5. Data quality and scope
# -----------------------------------------------------------------------------
with tab_quality:
    section_title("Dataset profile", "A quick audit of the file used to calculate the dashboard metrics.")
    quality_cols = st.columns(4, gap="medium")
    with quality_cols[0]:
        metric_card("SOURCE RECORDS", indian_number(quality["source_rows"]), "Rows in the original CSV")
    with quality_cols[1]:
        metric_card("USABLE RECORDS", indian_number(quality["usable_rows"]), "Rows used in analysis")
    with quality_cols[2]:
        metric_card("MISSING VALUES", indian_number(quality["missing_values_after_cleaning"]), "After required-field validation")
    with quality_cols[3]:
        metric_card("DUPLICATE ROWS", indian_number(quality["duplicate_rows"]), "Exact duplicate source rows")

    section_divider()
    st.markdown(
        f"<div class='insight'><b>Coverage:</b> {quality['date_min'].strftime('%d %b %Y')} to {quality['date_max'].strftime('%d %b %Y')} · {len(quality['categories'])} categories · {len(quality['sub_categories'])} sub-categories · {len(quality['cities'])} cities · {len(quality['states'])} state(s).</div>",
        unsafe_allow_html=True,
    )

    caveats = []
    if quality["product_column"] is None:
        caveats.append("No product-name field is present. Product performance is represented by sub-category.")
    if not quality["has_quantity"]:
        caveats.append("No quantity/units field is present. The dashboard cannot calculate units sold or average selling price per unit.")
    if len(quality["states"]) == 1:
        caveats.append(f"Only {quality['states'][0]} appears in the State column; state rankings are not meaningful for this file.")
    if "North" in df["Region"].values and int((df["Region"] == "North").sum()) <= 5:
        caveats.append("North has five or fewer transaction records and should be interpreted as a very small sample.")
    if quality["invalid_rows_removed"]:
        caveats.append(f"{quality['invalid_rows_removed']} rows with missing or invalid required values were excluded from analysis.")
    if caveats:
        st.markdown("#### Interpretation limits")
        for item in caveats:
            st.markdown(f"- {item}")

    section_title("Field-level profile", "The table shows the prepared dataset fields, types and distinct-value counts.")
    visible_columns = [c for c in ["Order ID", "Customer Name", "Category", "Sub Category", "City", "Order Date", "Region", "Sales", "Discount", "Profit", "State"] if c in df.columns]
    profile_rows = []
    for col in visible_columns:
        profile_rows.append(
            {
                "Field": col,
                "Data type": str(df[col].dtype),
                "Distinct values": int(df[col].nunique(dropna=True)),
                "Missing": int(df[col].isna().sum()),
            }
        )
    st.dataframe(pd.DataFrame(profile_rows), use_container_width=True, hide_index=True)

    section_title("Data preview", "First ten cleaned records. Use this to verify the fields and values behind the charts.")
    st.dataframe(df[visible_columns].head(10), use_container_width=True, hide_index=True)

st.markdown(
    "<div style='padding-top:22px;color:#879189;font-size:.72rem;text-align:center;'>SUPERMART · BUSINESS PERFORMANCE DASHBOARD · Built with Python, Streamlit, Pandas and Plotly</div>",
    unsafe_allow_html=True,
)