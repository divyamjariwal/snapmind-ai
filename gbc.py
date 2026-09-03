import pandas as pd
import plotly.express as px

# ----------------------------
# Dataset Category Distribution
# ----------------------------

df = pd.DataFrame({
    "Category": [
        "Medical",
        "Shopping",
        "Entertainment",
        "Finance",
        "Food & Restaurant",
        "Programming",
        "Family",
        "User Interface",
        "Web & Internet",
        "AI & ML",
        "Documents",
        "Others"
    ],
    "Count": [
        19,
        22,
        36,
        22,
        20,
        24,
        13,
        18,
        9,
        24,
        13,
        20
    ]
})

# ----------------------------
# Plot
# ----------------------------

fig = px.bar(
    df,
    x="Category",
    y="Count",
    text="Count",
    color_discrete_sequence=["#4C78A8"]
)

# ----------------------------
# Formatting
# ----------------------------

fig.update_traces(

    texttemplate="%{text}",

    textposition="outside",

    marker_line_color="black",

    marker_line_width=0.6,

    cliponaxis=False

)

fig.update_layout(

    font=dict(
        family="Times New Roman",
        size=18,
        color="black"
    ),

    paper_bgcolor="white",

    plot_bgcolor="white",

    width=1000,

    height=500,

    margin=dict(
        l=70,
        r=30,
        t=20,
        b=80
    ),

    showlegend=False

)

# ----------------------------
# X-axis
# ----------------------------

fig.update_xaxes(

    title_text="Category",

    tickangle=-30,

    showline=True,

    linewidth=2,

    linecolor="black",

    mirror=True,

    ticks="outside",

    tickfont=dict(size=14),

    title_font=dict(size=18)

)

# ----------------------------
# Y-axis
# ----------------------------

fig.update_yaxes(

    title_text="Number of Screenshots",

    showline=True,

    linewidth=2,

    linecolor="black",

    mirror=True,

    ticks="outside",

    tickfont=dict(size=16),

    title_font=dict(size=18),

    gridcolor="lightgray",

    gridwidth=0.8

)

# ----------------------------
# Show
# ----------------------------

fig.show()

# ----------------------------
# Save (High Resolution)
# ----------------------------

fig.write_image(
    "dataset_category_distribution.png",
    width=1000,
    height=500,
    scale=3
)