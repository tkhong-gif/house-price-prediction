"""Stage 3: add the modeling features to the cleaned properties table.
They cover the house's age, neighborhood sale prices and price growth (price_momentum),
and access to schools, health care, emergency services and activities from the Overture
places. training.py recomputes the neighborhood features from training rows only."""

from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree
from src.utils.common import read_dataframe, resolve_path, save_dataframe
from src.utils.load_config import load_config

CURRENT_YEAR = datetime.now().year
EARTH_RADIUS = 3959

MOMENTUM_START = pd.Timestamp("2020-01-01")
MOMENTUM_END = pd.Timestamp("2023-01-01")
MIN_MOMENTUM_SALES = 30

COUNT_RADIUS_MILES = 5
MAX_DISTANCE_MILES = 20

# Never saved in the feature table, so it can be uploaded to S3 as is.
PRIVATE_COLUMNS = ["owner_name", "situs_street_num", "situs_street_name", "situs_zip", "deed_book", "deed_page"]

ED_NAME_PATTERN = r"(?i:emergency department|emergency room)|\b(?:ER|ED)$"
ED_NAME_EXCLUDED_CATS = ["veterinarian", "emergency_pet_hospital", "dental_clinic"]
ED_HOSPITAL_NAMES = [
    "Atrium Health University City", "Atrium Health Pineville", "Carolinas Medical Center Mercy",
    "Novant Health Presbyterian Medical Center", "Novant Health Matthews Medical Center",
    "Novant Health Ballantyne Medical Center",
    "Novant Huntersville L&D Unit",
    "Novant Health Heart & Vascular Institute - Mint Hill",
    "Atrium Health Union", "Atrium Health Union West", "Atrium Health Cabarrus",
    "Atrium Health Kannapolis", "Lake Norman Regional Medical Center",
]

EDUCATION_CATS = ["school", "elementary_school", "middle_school", "high_school", "private_school"]
HEALTH_CARE_CATS = [
    "health_care", "doctors_office", "family_practice", "internal_medicine", "pediatric_clinic",
    "public_health_clinic", "urgent_care_clinic", "outpatient_care_facility", "dental_clinic",
    "general_dentistry", "pharmacy",
    "hospital",
]
EMERGENCY_CATS = {
    "fire": ["fire_station"],
    "police": ["police_station"],
    "medical": ["emergency_department_verified"],
}
ACTIVITY_CATS = [
    "park", "playground", "dog_park", "hiking_trail", "nature_reserve", "botanical_garden",
    "golf_course", "gym", "sport_or_fitness_facility", "skate_park", "trampoline_park",
    "ice_skating_rink", "bowling_alley", "movie_theater", "theatre_venue", "music_venue",
    "stadium_arena", "amusement_park", "arts_and_entertainment", "museum", "art_museum",
    "history_museum", "science_museum", "childrens_museum", "zoo", "aquarium", "library",
    "community_center", "shopping_mall",
]

def add_property_age(df):
    """Add `property_age`: the current year minus the year built."""
    df["property_age"] = CURRENT_YEAR - df["year_built"]
    return df


def add_price_per_sqft(df):
    """Add `price_per_sqft` (sale price / heated area), only for arms-length sales
    with heated area above 0. It is missing for every other row."""
    df["price_per_sqft"] = np.nan
    valid = df["arms_length_sale"] & df["heated_area"].gt(0)
    df.loc[valid, "price_per_sqft"] = df.loc[valid, "sale_price"] / df.loc[valid, "heated_area"]
    return df

def nearest_distance(house_lat, house_lon, place_lat, place_lon):
    """Distance (miles) and index of the nearest place for each house."""
    house_rad = np.radians(np.column_stack([house_lat, house_lon]))
    place_rad = np.radians(np.column_stack([place_lat, place_lon]))
    tree = BallTree(place_rad, metric="haversine")
    dist_rad, idx = tree.query(house_rad, k=1)
    return dist_rad[:, 0] * EARTH_RADIUS, idx[:, 0]


def label_emergency_departments(places):
    """Relabel real emergency departments (by name, see ED_NAME_PATTERN and
    ED_HOSPITAL_NAMES) as emergency_department_verified. Leftover emergency_department
    places, which are mostly individual doctors, stay out of every group."""
    places = places.dropna(subset=["lat", "lon"]).copy()
    named_ed = places["name"].str.contains(ED_NAME_PATTERN, na=False) & ~places["cat"].isin(ED_NAME_EXCLUDED_CATS)
    places.loc[named_ed | places["name"].isin(ED_HOSPITAL_NAMES), "cat"] = "emergency_department_verified"
    return places


def nearest_place_miles(house_df, places, cats):
    """Miles to the nearest place in `cats`, capped at MAX_DISTANCE_MILES. NaN for houses
    missing coordinates."""
    places = places[places["cat"].isin(cats)]
    houses = house_df[["latitude", "longitude"]].dropna()
    distance, _ = nearest_distance(houses["latitude"], houses["longitude"], places["lat"], places["lon"])
    return pd.Series(np.minimum(distance, MAX_DISTANCE_MILES), index=houses.index).reindex(house_df.index)


def places_within_miles(house_df, places, radius_miles, cats=None):
    """Number of places in `cats` (default: any category) within radius_miles of each
    house. NaN for houses missing coordinates."""
    places = places[places["cat"].isin(cats)] if cats else places.dropna(subset=["cat"])
    houses = house_df[["latitude", "longitude"]].dropna()
    tree = BallTree(np.radians(places[["lat", "lon"]]), metric="haversine")
    counts = tree.query_radius(np.radians(houses), r=radius_miles / EARTH_RADIUS, count_only=True)
    return pd.Series(counts, index=houses.index).reindex(house_df.index)


def add_accessibility(df, nc_places_df):
    """Add the accessibility features from the places table: distance to the nearest
    school, fire station, police station and emergency department, the number of
    places within COUNT_RADIUS_MILES, and the share of those places that are health
    care or activities."""
    places = label_emergency_departments(nc_places_df)
    df["education_nearest_miles"] = nearest_place_miles(df, places, EDUCATION_CATS)
    df["places_count"] = places_within_miles(df, places, COUNT_RADIUS_MILES)
    df["health_care_share"] = places_within_miles(df, places, COUNT_RADIUS_MILES, HEALTH_CARE_CATS) / df["places_count"]
    for name, cats in EMERGENCY_CATS.items():
        df[f"emergency_{name}_miles"] = nearest_place_miles(df, places, cats)
    df["activity_share"] = places_within_miles(df, places, COUNT_RADIUS_MILES, ACTIVITY_CATS) / df["places_count"]
    return df

def add_neighborhood_aggregates(df, source=None):
    """Median price_per_sqft and sale count per neighborhood, computed from `source`
    rows (default: df itself) - training.py passes its training rows so test rows'
    sales never feed their own features."""
    source = df if source is None else source
    group_cols = ["county", "neighborhood_code"]
    agg = (
        source.loc[source["price_per_sqft"].notna()]
        .groupby(group_cols)["price_per_sqft"]
        .agg(neighborhood_median_price_per_sqft="median", neighborhood_sale_count="count")
        .reset_index()
    )
    return df.merge(agg, on=group_cols, how="left")


def _growth_by(sales, keys):
    """Yearly growth rate of price_per_sqft per group - exp of the least-squares slope of
    log(price_per_sqft) against time in years, minus 1 - and the number of sales."""
    sales = sales.assign(xy=sales["t"] * sales["log_ppsf"], xx=sales["t"] ** 2)
    groups = sales.groupby(keys)
    m = groups[["t", "log_ppsf", "xy", "xx"]].mean()
    slope = (m["xy"] - m["t"] * m["log_ppsf"]) / (m["xx"] - m["t"] ** 2)
    return pd.DataFrame({"growth": np.expm1(slope), "sales": groups.size()}).reset_index()


def add_price_momentum(df, source=None):
    """Yearly growth of price per sq ft in the house's neighborhood, or its area's when the neighborhood has fewer than MIN_MOMENTUM_SALES sales.
    Computed from `source` rows (default: df itself); it partly reflects which houses
    happened to sell."""
    source = df if source is None else source
    sale_date = pd.to_datetime(source["sale_date"], format="mixed")
    in_window = source["price_per_sqft"].notna() & (sale_date >= MOMENTUM_START) & (sale_date < MOMENTUM_END)
    sales = pd.DataFrame({
        "county": source["county"], "neighborhood_code": source["neighborhood_code"], "area": source["area"],
        "t": (sale_date - MOMENTUM_START).dt.days / 365.25,
        "log_ppsf": np.log(source["price_per_sqft"]),
    })[in_window]

    nbhd = _growth_by(sales, ["county", "neighborhood_code"])
    area = _growth_by(sales, ["area"])
    out = df.merge(nbhd, on=["county", "neighborhood_code"], how="left").merge(
        area[["area", "growth"]].rename(columns={"growth": "area_growth"}), on="area", how="left",
    )
    out["price_momentum"] = out["growth"].where(out["sales"] >= MIN_MOMENTUM_SALES, out["area_growth"])
    return out.drop(columns=["growth", "sales", "area_growth"])


def build_features(df, nc_places_df):
    """Apply every feature step in order and return the feature table."""
    df = add_property_age(df)
    df = add_price_per_sqft(df)
    df = add_neighborhood_aggregates(df)
    df = add_price_momentum(df)
    df = add_accessibility(df, nc_places_df)
    return df


def run():
    """Stage 3: read the cleaned properties and the places map, build all features and
    save data/features/properties_features.csv."""
    cfg = load_config()
    processed_path = resolve_path(cfg, "processed_data")
    features_path = resolve_path(cfg, "features_data")

    clean = read_dataframe(processed_path, "properties_clean.csv", parse_dates=["sale_date"])
    clean["arms_length_sale"] = clean["arms_length_sale"].astype(bool)
    places = read_dataframe(processed_path, "nc_places_map.csv")

    features = build_features(clean, places).drop(columns=PRIVATE_COLUMNS, errors="ignore")
    save_dataframe(features, features_path, "properties_features.csv")
    return features


if __name__ == "__main__":
    run()
