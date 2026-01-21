import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

import plotly.express as px
import plotly.graph_objects as go

from dash import Dash, dcc, html, Input, Output


# Load + basic cleaning
CSV_PATH = "Life_Expectancy_Data.csv"
df = pd.read_csv(CSV_PATH)

# Standardize column names (spaces, slashes, hyphens)
df.columns = (
    df.columns
    .str.strip()
    .str.replace(" ", "_", regex=False)
    .str.replace("/", "_", regex=False)
    .str.replace("-", "_", regex=False)
)

# Optional: ensure numeric where expected (safe)
for col in df.columns:
    if col not in ["Country", "Status"]:
        df[col] = pd.to_numeric(df[col], errors="ignore")

# Confirm target exists
TARGET = "Life_expectancy"
assert TARGET in df.columns, f"Target column '{TARGET}' not found. Columns: {df.columns.tolist()}"

# Use these key columns for correlation (similar to your wrangle/profile)
corr_cols = [
    "Life_expectancy",
    "Schooling",
    "Income_composition_of_resources",
    "Adult_Mortality",
    "BMI",
    "GDP",
    "percentage_expenditure",
    "HIV_AIDS",
    "thinness_5_9_years",
]
corr_cols = [c for c in corr_cols if c in df.columns]

# Regression features (your 18 features)
features = [
    "Adult_Mortality", "infant_deaths", "Alcohol",
    "percentage_expenditure", "Hepatitis_B", "Measles",
    "BMI", "under_five_deaths", "Polio", "Total_expenditure",
    "Diphtheria", "HIV_AIDS", "GDP", "Population",
    "thinness_1_19_years", "thinness_5_9_years",
    "Income_composition_of_resources", "Schooling"
]
features = [c for c in features if c in df.columns]  # safety
df_model = df.dropna(subset=features + [TARGET]).copy()

# Train model once (fast + consistent)
X = df_model[features]
y = df_model[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
R2 = float(r2_score(y_test, y_pred))
RMSE = float(np.sqrt(mean_squared_error(y_test, y_pred)))

# Put predictions into a dataframe for plotting
df_pred = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})


# Color-blind safe palette (no red/green)
status_colors = {
    "Developed": "#1f77b4",   # blue
    "Developing": "#ff7f0e",  # orange
}


# Dash App

app = Dash(__name__)
server = app.server  # needed for gunicorn deployment

year_min = int(df["Year"].min()) if "Year" in df.columns else 2000
year_max = int(df["Year"].max()) if "Year" in df.columns else 2015

app.layout = html.Div(
    style={"fontFamily": "Arial", "margin": "16px"},
    children=[
        html.H2("Life Expectancy Dashboard (Wrangle/Profile + Model)"),
        html.P(
            "Interactive dashboard showing exploratory insights and regression model results. "
            "Use filters and selection to explore relationships."
        ),

        # Controls row
        html.Div(
            style={"display": "flex", "gap": "16px", "flexWrap": "wrap"},
            children=[
                html.Div(
                    style={"minWidth": "260px"},
                    children=[
                        html.Label("Filter by Status"),
                        dcc.Dropdown(
                            id="status_filter",
                            options=[{"label": "All", "value": "All"}] + [
                                {"label": s, "value": s}
                                for s in sorted(df["Status"].dropna().unique())
                            ],
                            value="All",
                            clearable=False
                        ),
                    ],
                ),
                html.Div(
                    style={"minWidth": "360px"},
                    children=[
                        html.Label("Filter by Year Range"),
                        dcc.RangeSlider(
                            id="year_slider",
                            min=year_min,
                            max=year_max,
                            value=[year_min, year_max],
                            marks={year_min: str(year_min), year_max: str(year_max)},
                            step=1
                        ),
                    ],
                ),
                html.Div(
                    style={"minWidth": "220px"},
                    children=[
                        html.Label("Selected points"),
                        html.Div(id="selection_info", style={"marginTop": "6px"})
                    ],
                ),
            ],
        ),

        html.Hr(),

        # Grid of charts
        html.Div(
            style={
                "display": "grid",
                "gridTemplateColumns": "repeat(2, minmax(320px, 1fr))",
                "gap": "18px"
            },
            children=[
                dcc.Graph(id="corr_heatmap"),
                dcc.Graph(id="schooling_scatter", config={"displayModeBar": True}),
                dcc.Graph(id="income_scatter"),
                dcc.Graph(id="hiv_scatter"),
            ],
        ),

        html.Div(style={"marginTop": "18px"}, children=[
            dcc.Graph(id="pred_vs_actual")
        ]),

        html.Div(
            style={"marginTop": "8px", "fontSize": "12px", "color": "#444"},
            children=[
                html.Div(f"Model: Multiple Linear Regression | Test R² = {R2:.3f} | RMSE = {RMSE:.3f}"),
                html.Div("Brushing & linking: Use box/lasso select on the Schooling scatter to filter other views.")
            ]
        )
    ]
)


def apply_filters(base: pd.DataFrame, status_value: str, year_range):
    dff = base.copy()

    # Status filter
    if status_value != "All" and "Status" in dff.columns:
        dff = dff[dff["Status"] == status_value]

    # Year filter
    if "Year" in dff.columns and year_range is not None:
        y0, y1 = year_range
        dff = dff[(dff["Year"] >= y0) & (dff["Year"] <= y1)]

    return dff


@app.callback(
    Output("selection_info", "children"),
    Input("schooling_scatter", "selectedData"),
)
def show_selection_info(selectedData):
    if not selectedData or "points" not in selectedData:
        return "No selection (showing all filtered data)."
    return f"{len(selectedData['points'])} points selected (linked across charts)."


@app.callback(
    Output("corr_heatmap", "figure"),
    Output("schooling_scatter", "figure"),
    Output("income_scatter", "figure"),
    Output("hiv_scatter", "figure"),
    Output("pred_vs_actual", "figure"),
    Input("status_filter", "value"),
    Input("year_slider", "value"),
    Input("schooling_scatter", "selectedData"),
)
def update_figures(status_value, year_range, selectedData):

    # Base filtered dataset (Wrangle/Profile charts)
    dff = apply_filters(df.dropna(subset=corr_cols), status_value, year_range)

    # Brushing & linking: if user selects points in schooling scatter,
    # filter dff down to selected indices.
    if selectedData and "points" in selectedData and len(selectedData["points"]) > 0:
        # selectedData points contain 'customdata' if we set it; easier is to use pointIndex,
        # but that is within the plotted array. We'll embed row index via customdata.
        selected_idx = [p["customdata"][0] for p in selectedData["points"] if "customdata" in p]
        if selected_idx:
            dff = dff.loc[dff.index.intersection(selected_idx)]

    # 1. Correlation heatmap 
    corr = dff[corr_cols].corr(numeric_only=True)
    heatmap = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            zmin=-1, zmax=1,
            colorscale="RdBu"  # diverging; not a red/green pair
        )
    )
    heatmap.update_layout(
        title="Correlation Matrix (Filtered)",
        margin=dict(l=60, r=20, t=50, b=40)
    )

    #2. Life vs Schooling (brushing source)
    if "Schooling" in dff.columns:
        schooling_fig = px.scatter(
            dff,
            x="Schooling",
            y="Life_expectancy",
            color="Status" if "Status" in dff.columns else None,
            color_discrete_map=status_colors,
            hover_data=["Country", "Year"] if "Year" in dff.columns else ["Country"],
            custom_data=[dff.index],  # enables brushing via selectedData customdata
            title="Life Expectancy vs Schooling (Select points to link)"
        )
    else:
        schooling_fig = go.Figure().update_layout(title="Life Expectancy vs Schooling (missing column)")

    schooling_fig.update_traces(marker=dict(size=7, opacity=0.65))
    schooling_fig.update_layout(margin=dict(l=60, r=20, t=50, b=50), legend_title_text="Status")

    # 3. Life vs Income composition
    if "Income_composition_of_resources" in dff.columns:
        income_fig = px.scatter(
            dff,
            x="Income_composition_of_resources",
            y="Life_expectancy",
            color="Status" if "Status" in dff.columns else None,
            color_discrete_map=status_colors,
            hover_data=["Country", "Year"] if "Year" in dff.columns else ["Country"],
            title="Life Expectancy vs Income Composition"
        )
        income_fig.update_traces(marker=dict(size=7, opacity=0.65))
        income_fig.update_layout(margin=dict(l=60, r=20, t=50, b=50), legend_title_text="Status")
    else:
        income_fig = go.Figure().update_layout(title="Life Expectancy vs Income Composition (missing column)")

    # 4. Life vs HIV/AIDS
    if "HIV_AIDS" in dff.columns:
        hiv_fig = px.scatter(
            dff,
            x="HIV_AIDS",
            y="Life_expectancy",
            color="Status" if "Status" in dff.columns else None,
            color_discrete_map=status_colors,
            hover_data=["Country", "Year"] if "Year" in dff.columns else ["Country"],
            title="Life Expectancy vs HIV/AIDS"
        )
        hiv_fig.update_traces(marker=dict(size=7, opacity=0.65))
        hiv_fig.update_layout(margin=dict(l=60, r=20, t=50, b=50), legend_title_text="Status")
    else:
        hiv_fig = go.Figure().update_layout(title="Life Expectancy vs HIV/AIDS (missing column)")

    # 5 Model: Predicted vs Actual (model stage)
    # This is from the regression you already built; keep stable and clear.
    pred_fig = px.scatter(
        df_pred,
        x="Actual",
        y="Predicted",
        title=f"Predicted vs Actual Life Expectancy (R² = {R2:.3f})"
    )
    # reference line (black dashed)
    mn = float(min(df_pred["Actual"].min(), df_pred["Predicted"].min()))
    mx = float(max(df_pred["Actual"].max(), df_pred["Predicted"].max()))
    pred_fig.add_trace(
        go.Scatter(
            x=[mn, mx], y=[mn, mx],
            mode="lines",
            line=dict(color="black", dash="dash"),
            name="Perfect prediction"
        )
    )
    pred_fig.update_traces(marker=dict(color="dimgray", opacity=0.65))
    pred_fig.update_layout(
        xaxis_title="Actual Life Expectancy",
        yaxis_title="Predicted Life Expectancy",
        margin=dict(l=60, r=20, t=50, b=50),
        showlegend=True
    )

    return heatmap, schooling_fig, income_fig, hiv_fig, pred_fig


if __name__ == "__main__":
    app.run(debug=True)
