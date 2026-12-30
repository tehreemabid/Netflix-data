"""Netflix Data Analysis Dashboard (run with: streamlit run app.py)"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Netflix Data Analysis", layout="wide")

RED = "#E50914"
DARK_RED = "#9B1B22"
COLORS = {"Movie": RED, "TV Show": DARK_RED}

st.markdown(
    """
    <style>
    /* Page and sidebar */
    .stApp { background-color: #080808; color: #E0E0E0; }
    [data-testid="stSidebar"] { background-color: #111111; border-right: 1px solid #2A2A2A; }
    [data-testid="stHeader"] { background: #080808; }
    [data-testid="stHeader"] * { color: #E0E0E0; }

    /* Headings and text */
    .stApp h1, .stApp h2, .stApp h3 { color: #FFFFFF !important; }
    .stApp h1 { border-bottom: 3px solid #E50914; padding-bottom: 12px; }
    .stApp h2, .stApp h3 {
        border-left: 4px solid #E50914; padding: 2px 0 2px 12px !important;
        margin: 18px 0 8px 0;
    }
    .stApp p, .stApp li, .stApp label, [data-testid="stCaptionContainer"] {
        color: #E0E0E0 !important; opacity: 1 !important;
    }

    /* Summary cards */
    [data-testid="stMetric"] {
        background: #1A1A1A; border: 1px solid rgba(229, 9, 20, 0.45);
        border-radius: 12px; padding: 18px;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.6);
    }
    .stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricValue"] * {
        color: #FFFFFF !important; font-weight: 700;
    }

    /* Dropdown filters */
    [data-testid="stMultiSelect"] [role="group"], [data-baseweb="select"] > div {
        background-color: #1A1A1A !important; border-color: #4A4A4A !important;
        border-radius: 8px;
    }
    [data-testid="stMultiSelect"] input, [data-testid="stMultiSelect"] button,
    [data-testid="stMultiSelect"] svg { color: #FFFFFF !important; }
    [data-testid="stMultiSelect"] input::placeholder { color: #E0E0E0 !important; opacity: 1; }
    [role="listbox"] { background-color: #1A1A1A !important; }
    [role="option"], [role="option"] * { color: #FFFFFF !important; }
    [role="option"]:hover { background-color: #3A1013 !important; }

    /* Upload box, expander and buttons */
    [data-testid="stFileUploaderDropzone"], [data-testid="stExpander"] details {
        background-color: #1A1A1A; border: 1px solid #333333; border-radius: 10px;
    }
    [data-testid="stFileUploaderDropzone"] * { color: #E0E0E0; }
    .stApp button[kind="secondary"], [data-testid="stDownloadButton"] button {
        background-color: #1A1A1A; color: #FFFFFF; border: 1px solid #E50914;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Loading and light standardisation ----------
def find_local_file():
    folder = Path(__file__).parent
    for name in ["Netflix Data.csv", "Netflix Data 1.csv",
                 "Netflix_Data.csv", "Netflix_Data_1.csv"]:
        if (folder / name).exists():
            return folder / name
    return None


@st.cache_data
def load_data(source):
    """Read the CSV and tidy it in memory. The file itself is never changed."""
    df = pd.read_csv(source)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    notes = []

    # Remove extra spaces from every text column
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    if before > len(df):
        notes.append(f"Removed {before - len(df)} fully repeated rows.")

    # Each entry: column -> {spelling found in the data: standard spelling}
    fixes = {
        "country": {"USA": "United States", "U.S.A": "United States",
                    "U.K.": "United Kingdom", "Indai": "India",
                    "South Krea": "South Korea"},
        "release_year": {"twenty twenty": "2020"},
        "platform": {"netflix": "Netflix", "NETFLIX": "Netflix",
                     "Sony ent. television": "Sony Entertainment Television"},
        "age_rating": {"TV 14": "TV-14", "U A 13+": "U/A 13+"},
        "title": {"stranger things": "Stranger Things",
                  "breaking bad": "Breaking Bad",
                  "kaun banega crorepati": "Kaun Banega Crorepati"},
    }
    changed = 0
    for col, mapping in fixes.items():
        if col in df.columns:
            changed += int(df[col].isin(list(mapping)).sum())
            df[col] = df[col].replace(mapping)
    if changed:
        notes.append(f"Standardised {changed} inconsistent spellings or formats.")

    for col in ["release_year", "imdb_rating"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "imdb_rating" in df.columns:
        df.loc[~df["imdb_rating"].between(0, 10), "imdb_rating"] = float("nan")

    # Flag contradictions but do not guess the correct value
    if {"type", "duration"} <= set(df.columns):
        dur = df["duration"].fillna("").str.lower()
        kind = df["type"].fillna("").str.lower()
        bad = ((kind == "movie") & dur.str.contains("season")) | (
            (kind == "tv show") & dur.str.startswith("movie"))
        if bad.any():
            notes.append(f"{int(bad.sum())} rows have a duration that contradicts "
                         "their type (left unchanged).")
    return df, notes


def split_values(series):
    """Turn 'Crime / Drama' into separate rows: 'Crime' and 'Drama'."""
    parts = series.dropna().astype(str).str.split(r"\s*[/,]\s*", regex=True).explode()
    parts = parts.str.strip().str.title()
    parts = parts.replace({"Sci Fi": "Sci-Fi"})
    return parts[parts != ""]


def has(df, *cols):
    """True when every column exists and contains at least one value."""
    return all(c in df.columns and df[c].notna().any() for c in cols)


def show_chart(fig, height=420, legend=False):
    fig.update_layout(
        template="plotly_dark", height=height, showlegend=legend,
        paper_bgcolor="#0D0D0D", plot_bgcolor="#0D0D0D",
        font=dict(color="#E0E0E0", size=13),
        margin=dict(l=10, r=40, t=20, b=10),
    )
    fig.update_xaxes(gridcolor="#262626", tickfont_color="#E0E0E0")
    fig.update_yaxes(gridcolor="#262626", tickfont_color="#E0E0E0")
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def top10_bar(counts, label):
    data = counts.head(10).rename_axis(label).reset_index(name="Titles")
    fig = px.bar(data, x="Titles", y=label, orientation="h", text="Titles",
                 color_discrete_sequence=[RED])
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_traces(textposition="outside", cliponaxis=False)
    show_chart(fig)


# ---------- Header and data source ----------
st.title("Netflix Data Analysis Dashboard")
st.write("Explore content types, genres, release years, countries and ratings.")

uploaded = st.sidebar.file_uploader("Upload CSV (optional)", type="csv")
source = uploaded if uploaded is not None else find_local_file()
if source is None:
    st.info("Upload your CSV in the sidebar, or place 'Netflix Data.csv' "
            "in the same folder as app.py.")
    st.stop()

try:
    df, notes = load_data(source)
except Exception as error:
    st.error(f"The CSV file could not be read: {error}")
    st.stop()

if df.empty:
    st.warning("The CSV file has no rows.")
    st.stop()

with st.expander("About this dataset"):
    st.write(f"{len(df)} rows and {len(df.columns)} columns after preparation.")
    for note in notes:
        st.write("- " + note)
    st.dataframe(pd.DataFrame({
        "Column": df.columns,
        "Data type": df.dtypes.astype(str).values,
        "Missing values": df.isna().sum().values,
    }), hide_index=True)

# ---------- Filters (an empty selection means "show all") ----------
st.sidebar.header("Filters")
filtered = df.copy()

if has(df, "type"):
    chosen = st.sidebar.multiselect("Content type", sorted(df["type"].dropna().unique()))
    if chosen:
        filtered = filtered[filtered["type"].isin(chosen)]
else:
    st.sidebar.caption("Content type filter unavailable: no 'type' data.")

if has(df, "release_year"):
    low, high = int(df["release_year"].min()), int(df["release_year"].max())
    if low < high:
        start, end = st.sidebar.slider("Release year", low, high, (low, high))
        # Only filter when the range is narrowed, so rows with no year are kept
        if (start, end) != (low, high):
            filtered = filtered[filtered["release_year"].between(start, end)]
    else:
        st.sidebar.caption(f"All dated titles were released in {low}.")
else:
    st.sidebar.caption("Year filter unavailable: no 'release_year' data.")

if has(df, "genre"):
    genres = sorted(split_values(df["genre"]).unique())
    chosen = st.sidebar.multiselect("Genre", genres)
    if chosen:
        parts = split_values(filtered["genre"])
        filtered = filtered[filtered.index.isin(parts[parts.isin(chosen)].index)]
else:
    st.sidebar.caption("Genre filter unavailable: no 'genre' data.")

if filtered.empty:
    st.warning("No titles match these filters. Try removing one.")
    st.stop()

# ---------- Summary ----------
st.header("Summary")
kind = filtered["type"].str.lower() if has(filtered, "type") else None
cols = st.columns(3)
cols[0].metric("Total titles", len(filtered))
cols[1].metric("Movies", int((kind == "movie").sum()) if kind is not None else "N/A")
cols[2].metric("TV shows", int((kind == "tv show").sum()) if kind is not None else "N/A")

cols = st.columns(3)
cols[0].metric("Average IMDb rating",
               f"{filtered['imdb_rating'].mean():.2f}" if has(filtered, "imdb_rating") else "N/A")
cols[1].metric("Countries",
               split_values(filtered["country"]).nunique() if has(filtered, "country") else "N/A")
cols[2].metric("Genres",
               split_values(filtered["genre"]).nunique() if has(filtered, "genre") else "N/A")
st.caption("A title is one row in your file. The same name can appear in more than one row.")

# ---------- Top 10 movies ----------
st.header("Top 10 Movies by IMDb Rating")
if has(df, "imdb_rating", "title", "type"):
    movies = filtered[filtered["type"].str.lower() == "movie"].dropna(
        subset=["imdb_rating", "title"])
    if movies.empty:
        st.info("No rated movies match the current filters.")
    else:
        st.write("Highest values in the imdb_rating column. Age certificates are not used. "
                 "Ties are ordered alphabetically.")
        top = movies.sort_values(["imdb_rating", "title"], ascending=[False, True]).head(10).copy()
        top["Movie"] = top["title"]
        if has(top, "release_year"):
            top["Movie"] += top["release_year"].map(
                lambda y: f" ({int(y)})" if pd.notna(y) else "")
        # Keep separate bars when two rows share the same title and year
        repeat = top["Movie"].duplicated(keep=False)
        if repeat.any():
            ids = top["show_id"] if "show_id" in top.columns else top.index.to_series()
            top.loc[repeat, "Movie"] += " [" + ids[repeat].astype(str) + "]"
        fig = px.bar(top, x="imdb_rating", y="Movie", orientation="h", text="imdb_rating",
                     color_discrete_sequence=[RED], labels={"imdb_rating": "IMDb rating"})
        fig.update_yaxes(autorange="reversed", title=None)
        fig.update_xaxes(range=[0, 10])
        show_chart(fig)
else:
    st.info("Movie ratings cannot be ranked because the file lacks usable title, type "
            "or imdb_rating data. Titles by age certificate are shown instead. A "
            "certificate describes audience suitability, not quality.")
    if has(filtered, "age_rating"):
        top10_bar(filtered["age_rating"].value_counts(), "Age certificate")

# ---------- Movies vs TV shows, and genres ----------
left, right = st.columns(2)
with left:
    st.header("Movies vs TV Shows")
    st.write("Number of titles of each content type.")
    if has(filtered, "type"):
        data = filtered["type"].value_counts().rename_axis("Type").reset_index(name="Titles")
        fig = px.bar(data, x="Type", y="Titles", text="Titles", color="Type",
                     color_discrete_map=COLORS)
        show_chart(fig)
    else:
        st.info("No content type data available.")

with right:
    st.header("Top 10 Genres")
    st.write("A title with two genres is counted once in each.")
    if has(filtered, "genre"):
        top10_bar(split_values(filtered["genre"]).value_counts(), "Genre")
    else:
        st.info("No genre data available.")

# ---------- Release years ----------
st.header("Titles by Release Year")
st.write("How many titles in this file were released each year. This is the release "
         "year, not the date a title was added to a platform.")
if has(filtered, "release_year"):
    years = filtered.dropna(subset=["release_year"]).copy()
    years["Year"] = years["release_year"].astype(int)
    group = ["Year", "type"] if has(years, "type") else ["Year"]
    data = years.groupby(group).size().reset_index(name="Titles")
    fig = px.bar(data, x="Year", y="Titles", color="type" if "type" in group else None,
                 color_discrete_map=COLORS, color_discrete_sequence=[RED],
                 labels={"type": "Type"})
    show_chart(fig, legend="type" in group)
else:
    st.info("No release year data available.")

# ---------- Countries ----------
st.header("Top 10 Countries")
st.write("Countries with the most titles. Rows with no country are left out.")
if has(filtered, "country"):
    # str.title() is not used here, so country names stay as written
    countries = filtered["country"].dropna().str.split(r"\s*[/,]\s*", regex=True).explode()
    top10_bar(countries[countries != ""].value_counts(), "Country")
else:
    st.info("No country data available.")

# ---------- Table ----------
st.header("Filtered Titles")
st.write("Click a column heading to sort the table.")
names = {"title": "Title", "type": "Type", "platform": "Platform", "country": "Country",
         "release_year": "Release year", "genre": "Genre", "age_rating": "Age certificate",
         "duration": "Duration", "imdb_rating": "IMDb rating", "trp_rating": "TRP rating",
         "estimated_viewers_millions": "Estimated viewers (millions)",
         "date_added": "Date added"}
columns = [c for c in names if c in filtered.columns] or list(filtered.columns)
table = filtered[columns].rename(columns=names)
config = {"Release year": st.column_config.NumberColumn(format="%d")}
st.dataframe(table, hide_index=True, column_config=config)
st.download_button("Download filtered data", table.to_csv(index=False),
                   "filtered_netflix_titles.csv", "text/csv")
