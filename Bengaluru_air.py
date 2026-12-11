import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid")
os.makedirs("outputs", exist_ok=True)

CITY = "Bengaluru"
SIX_CITIES = ["Bengaluru", "Chennai", "Delhi", "Hyderabad", "Kolkata", "Mumbai"]
POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3",
              "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"]
MAIN_POLL = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
BUCKET_ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
SEASON_ORDER = ["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"]
BUCKET_COLORS = {"Good": "#2ecc71", "Satisfactory": "#a3d977", "Moderate": "#f1c40f",
                 "Poor": "#e67e22", "Very Poor": "#e74c3c", "Severe": "#7b241c"}


def save(name):
    plt.tight_layout()
    plt.savefig(f"outputs/{name}.png", dpi=150)
    plt.show()


def find_csv():
    for p in ["city_day.csv", "/mnt/user-data/uploads/city_day.csv"]:
        if os.path.exists(p):
            return p
    try:
        import kagglehub
        folder = kagglehub.dataset_download("rohanrao/air-quality-data-in-india")
        return os.path.join(folder, "city_day.csv")
    except Exception as e:
        print("Kaggle download failed:", e)
        print("Please upload city_day.csv now...")
        from google.colab import files
        uploaded = files.upload()
        return list(uploaded.keys())[0]


CSV_PATH = find_csv()
raw = pd.read_csv(CSV_PATH)
print("Loaded:", CSV_PATH)

print("\n===== RAW DATA OVERVIEW =====")
print("Shape:", raw.shape)
print("\nColumns and dtypes:\n", raw.dtypes)
print("\nCities in file:", raw["City"].nunique())
print("Bengaluru rows:", (raw["City"] == CITY).sum())
print("\nMissing values per column (%):\n", (raw.isna().mean() * 100).round(2))

print("\n===== DUPLICATES =====")
print("Fully identical duplicate rows   :", raw.duplicated().sum())
print("Duplicate City+Date combinations :", raw.duplicated(subset=["City", "Date"]).sum())

df = raw.copy()
df.columns = df.columns.str.strip()
df["City"] = df["City"].str.strip().str.title()

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["Date", "City"])
num_cols = POLLUTANTS + ["AQI"]
df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")

before = len(df)
df = df.drop_duplicates()
df = df.drop_duplicates(subset=["City", "Date"], keep="first")
print(f"Duplicate rows removed: {before - len(df)}")

neg_count = int((df[POLLUTANTS] < 0).sum().sum())
aqi_over = int((df["AQI"] > 500).sum())
for col in POLLUTANTS:
    df.loc[df[col] < 0, col] = np.nan
df.loc[(df["AQI"] < 0) | (df["AQI"] > 500), "AQI"] = np.nan
print(f"Negative concentrations set to NaN: {neg_count}")
print(f"Rows with AQI above 500 set to NaN: {aqi_over}")

def season(m):
    if m in (1, 2):
        return "Winter"
    if m in (3, 4, 5):
        return "Pre-monsoon"
    if m in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-monsoon"

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Season"] = df["Month"].apply(season)
df["DayType"] = np.where(df["Date"].dt.dayofweek >= 5, "Weekend", "Weekday")

def aqi_bucket(x):
    if pd.isna(x):
        return np.nan
    if x <= 50:   return "Good"
    if x <= 100:  return "Satisfactory"
    if x <= 200:  return "Moderate"
    if x <= 300:  return "Poor"
    if x <= 400:  return "Very Poor"
    return "Severe"

df["Bucket_Calc"] = df["AQI"].apply(aqi_bucket)
df = df.sort_values(["City", "Date"]).reset_index(drop=True)
df.to_csv("outputs/city_day_clean.csv", index=False)

blr = df[df["City"] == CITY].copy()
print("\nClean shape:", df.shape, "| Bengaluru rows:", len(blr))
print("Bengaluru date range:", blr["Date"].min().date(), "to", blr["Date"].max().date())
print("Valid AQI -> all cities:", df["AQI"].notna().sum(), "| Bengaluru:", blr["AQI"].notna().sum())

print("\n===== RAW vs CLEAN =====")
summary = pd.DataFrame({
    "Raw": {"Rows": len(raw),
            "Total missing cells": int(raw[num_cols].isna().sum().sum()),
            "Duplicate rows": int(raw.duplicated().sum()),
            "AQI > 500": aqi_over},
    "Clean": {"Rows": len(df),
              "Total missing cells": int(df[num_cols].isna().sum().sum()),
              "Duplicate rows": int(df.duplicated().sum()),
              "AQI > 500": int((df["AQI"] > 500).sum())},
})
print(summary)

labelled = df.dropna(subset=["AQI_Bucket", "AQI"])
mismatch = (labelled["AQI_Bucket"] != labelled["Bucket_Calc"]).sum()
print(f"\nLabelled rows checked: {len(labelled)} | AQI_Bucket mismatches: {mismatch}")

print("\n===== MISSING VALUES (BENGALURU) =====")
miss_cols = POLLUTANTS + ["AQI"]
miss_pct = (blr[miss_cols].isna().mean() * 100).round(1).sort_values()
print(miss_pct)

plt.figure(figsize=(9, 6))
miss_pct.plot(kind="barh", color="#2a9d8f")
for i, v in enumerate(miss_pct.values):
    plt.text(v + 0.8, i, f"{v}%", va="center", fontsize=9)
plt.title("Bengaluru: missing readings (%)")
plt.xlabel("Missing (%)")
plt.xlim(0, 110)
save("01_missing_bengaluru")

plt.figure(figsize=(10, 5))
sns.heatmap(blr[miss_cols].isna().T, cbar=False, cmap="Greys", xticklabels=False)
plt.title("Bengaluru: missing-value map (dark = missing)")
plt.xlabel("Days (Jan 2015 -> Jul 2020)")
save("02_missing_heatmap")

print("\n===== OUTLIER FLAGS (1.5 x IQR) =====")
outlier_counts = {}
for col in MAIN_POLL + ["AQI"]:
    s = blr[col].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outlier_counts[col] = int(((s < lo) | (s > hi)).sum())
print(pd.Series(outlier_counts, name="Outlier readings"))

aqi = blr["AQI"].dropna()
bins = np.arange(0, 401, 25)

plt.figure(figsize=(10, 5))
plt.hist(aqi, bins=bins, color="#2a9d8f", edgecolor="white")
plt.axvline(aqi.mean(), color="red", linestyle="--", label=f"Mean = {aqi.mean():.1f}")
plt.axvline(aqi.median(), color="black", linestyle=":", label=f"Median = {aqi.median():.0f}")
plt.title(f"Distribution of observed daily AQI - Bengaluru (n={len(aqi)})")
plt.xlabel("AQI")
plt.ylabel("Number of days")
plt.legend()
save("03_hist_aqi")

plt.figure(figsize=(10, 5))
sns.histplot(aqi, bins=bins, kde=True, color="#2a9d8f")
plt.title("AQI histogram with density curve - Bengaluru")
save("04_hist_aqi_kde")

bin_share = (pd.cut(aqi, bins=bins, right=False).value_counts(normalize=True)
             .sort_index() * 100).round(1)
print("\nShare of days per AQI bin (%):\n", bin_share)
print("Most frequent bin:", bin_share.idxmax(), "| days:",
      int(pd.cut(aqi, bins=bins, right=False).value_counts().max()))

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.ravel(), MAIN_POLL):
    sns.histplot(blr[col].dropna(), bins=30, kde=True, ax=ax, color="#457b9d")
    ax.set_title(col)
plt.suptitle("Bengaluru pollutant distributions", y=1.02)
save("05_hist_pollutants")

bucket_blr = (blr["Bucket_Calc"].value_counts(normalize=True)
              .reindex(BUCKET_ORDER).fillna(0) * 100).round(1)
bucket_all = (df["Bucket_Calc"].value_counts(normalize=True)
              .reindex(BUCKET_ORDER).fillna(0) * 100).round(1)
print("\nAQI category share (%):\n", pd.DataFrame({"Bengaluru": bucket_blr, "All cities": bucket_all}))

plt.figure(figsize=(7, 7))
vals = bucket_blr[bucket_blr > 0]
plt.pie(vals, labels=vals.index, colors=[BUCKET_COLORS[b] for b in vals.index],
        autopct=lambda p: f"{p:.1f}%" if p > 2 else "", startangle=90,
        wedgeprops={"edgecolor": "white"}, pctdistance=0.78)
plt.title("Bengaluru: share of days by AQI category")
save("06_pie_bucket_bengaluru")

plt.figure(figsize=(7, 7))
vals = bucket_all[bucket_all > 0]
plt.pie(vals, labels=vals.index, colors=[BUCKET_COLORS[b] for b in vals.index],
        autopct=lambda p: f"{p:.1f}%" if p > 2 else "", startangle=90,
        wedgeprops={"edgecolor": "white", "width": 0.45}, pctdistance=0.78)
plt.title("All 26 cities: share of days by AQI category")
save("07_donut_bucket_all")

pd.DataFrame({"Bengaluru": bucket_blr, "All 26 cities": bucket_all}).plot(
    kind="bar", figsize=(10, 5), color=["#2a9d8f", "#e76f51"])
plt.title("Share of days in each severity category")
plt.ylabel("% of observed days")
plt.xticks(rotation=0)
save("08_bar_bucket_compare")

print(f"\nModerate or worse -> Bengaluru: {bucket_blr[['Moderate','Poor','Very Poor','Severe']].sum():.1f}%"
      f" | All cities: {bucket_all[['Moderate','Poor','Very Poor','Severe']].sum():.1f}%")

q1, q3 = aqi.quantile([0.25, 0.75])
iqr = q3 - q1
upper_fence = q3 + 1.5 * iqr
lower_fence = q1 - 1.5 * iqr
print(f"\nAQI median={aqi.median():.0f}, Q1={q1:.0f}, Q3={q3:.0f}, fences=({lower_fence:.0f}, {upper_fence:.0f})")
print("Above upper fence:", int((aqi > upper_fence).sum()), "| Below lower fence:", int((aqi < lower_fence).sum()))
print("Highest AQI:", aqi.max(), "on", blr.loc[blr["AQI"].idxmax(), "Date"].date())

plt.figure(figsize=(10, 6))
sns.boxplot(data=blr, x="Year", y="AQI", color="#8ecae6")
plt.axhline(upper_fence, color="red", linestyle="--", label=f"Upper fence = {upper_fence:.0f}")
plt.title("Bengaluru AQI by year with outlier threshold")
plt.legend()
save("09_boxplot_aqi_year")

plt.figure(figsize=(11, 5))
sns.boxplot(data=blr[["PM2.5", "PM10", "NO2", "SO2", "O3"]], palette="Set2")
plt.title("Bengaluru pollutant box plots")
plt.ylabel("Concentration")
save("10_boxplot_pollutants")

annual = blr.groupby("Year")["AQI"].agg(["mean", "count"]).round(2)
print("\nAnnual mean AQI:\n", annual)

plt.figure(figsize=(9, 5))
ax = sns.barplot(x=annual.index.astype(str), y=annual["mean"], color="#2a9d8f")
for i, v in enumerate(annual["mean"]):
    ax.text(i, v + 1, f"{v:.1f}", ha="center")
plt.title("Bengaluru annual mean AQI (2015 starts 21 Mar; 2020 ends 1 Jul)")
plt.xlabel("Year")
plt.ylabel("Mean AQI")
save("11_annual_mean_aqi")

monthly = blr.groupby("Month")["AQI"].mean().round(2)
print("\nMonthly mean AQI:\n", monthly)

plt.figure(figsize=(10, 5))
plt.plot(monthly.index, monthly.values, marker="o", color="#e76f51")
plt.xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
plt.title("Bengaluru mean AQI by calendar month")
plt.ylabel("Mean AQI")
save("12_monthly_mean_aqi")

ym = blr.pivot_table(index="Year", columns="Month", values="AQI", aggfunc="mean")
plt.figure(figsize=(11, 4.5))
sns.heatmap(ym, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.5,
            cbar_kws={"label": "Mean AQI"})
plt.title("Bengaluru mean AQI: year x month")
save("13_heatmap_year_month")

ts = blr.set_index("Date")["AQI"]
plt.figure(figsize=(12, 4.5))
plt.plot(ts.index, ts, alpha=0.35, color="grey", label="Daily AQI")
plt.plot(ts.index, ts.rolling(30, min_periods=10).mean(), color="#d62828", label="30-day rolling mean")
plt.title("Bengaluru daily AQI")
plt.legend()
save("14_timeseries_aqi")

season_stats = blr.groupby("Season")["AQI"].agg(["mean", "count"]).reindex(SEASON_ORDER).round(2)
print("\nSeasonal mean AQI:\n", season_stats)

plt.figure(figsize=(9, 5))
ax = sns.barplot(x=season_stats.index, y=season_stats["mean"], color="#2a9d8f")
for i, (m, n) in enumerate(zip(season_stats["mean"], season_stats["count"])):
    ax.text(i, m + 1, f"{m:.1f}\n(n={n})", ha="center")
plt.title("Bengaluru mean AQI by season")
plt.ylabel("Mean AQI")
save("15_season_mean_aqi")

winter = blr.loc[blr["Season"] == "Winter", "AQI"].dropna()
monsoon = blr.loc[blr["Season"] == "Monsoon", "AQI"].dropna()
u, p = stats.mannwhitneyu(winter, monsoon, alternative="two-sided")
print(f"Winter vs Monsoon: gap = {winter.mean() - monsoon.mean():.1f} points, Mann-Whitney p = {p:.2g}")

plt.figure(figsize=(9, 5))
sns.boxplot(data=blr, x="Season", y="AQI", order=SEASON_ORDER, palette="Set2")
plt.title("AQI distribution by season")
save("16_boxplot_season")

day_stats = blr.groupby("DayType")["AQI"].agg(["mean", "count"]).round(2)
print("\nWeekday vs weekend:\n", day_stats)
wd = blr.loc[blr["DayType"] == "Weekday", "AQI"].dropna()
we = blr.loc[blr["DayType"] == "Weekend", "AQI"].dropna()
u, p = stats.mannwhitneyu(wd, we, alternative="two-sided")
print(f"Weekend - weekday = {we.mean() - wd.mean():.2f} points, Mann-Whitney p = {p:.2f}")

plt.figure(figsize=(6, 5))
ax = sns.barplot(x=day_stats.index, y=day_stats["mean"], palette=["#457b9d", "#e76f51"])
for i, v in enumerate(day_stats["mean"]):
    ax.text(i, v + 1, f"{v:.1f}", ha="center")
plt.title("Weekday vs weekend mean AQI")
save("17_weekday_weekend")

valid_aqi = blr.groupby("Year")["AQI"].apply(lambda s: s.notna().mean() * 100).round(1)
valid_pm10 = blr.groupby("Year")["PM10"].apply(lambda s: s.notna().mean() * 100).round(1)
print("\nValid AQI share (%):\n", valid_aqi, "\nValid PM10 share (%):\n", valid_pm10)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, ser, title, col in zip(axes, [valid_aqi, valid_pm10],
                               ["Days with a valid AQI (%)", "Days with a valid PM10 (%)"],
                               ["#2a9d8f", "#e9c46a"]):
    ser.plot(kind="bar", ax=ax, color=col)
    for i, v in enumerate(ser.values):
        ax.text(i, v + 1, f"{v}", ha="center", fontsize=9)
    ax.set_title(title)
    ax.set_xlabel("Year")
plt.xticks(rotation=0)
save("18_valid_share_by_year")

city_mean = df.groupby("City")["AQI"].mean().sort_values()
rank = list(city_mean.index).index(CITY) + 1
print(f"\nBengaluru mean AQI = {city_mean[CITY]:.1f}, rank {rank} lowest of {len(city_mean)} cities")

plt.figure(figsize=(8, 9))
colors = ["#e76f51" if c == CITY else "#8ecae6" for c in city_mean.index]
plt.barh(city_mean.index, city_mean.values, color=colors)
plt.title("Mean AQI of all cities (Bengaluru highlighted)")
plt.xlabel("Mean AQI")
save("19_rank_all_cities")

wide = (df[df["City"].isin(SIX_CITIES)]
        .pivot(index="Date", columns="City", values="AQI").dropna())
print(f"\nCommon dates for six cities: {len(wide)} ({wide.index.min().date()} to {wide.index.max().date()})")
common_mean = wide.mean().sort_values()
common_mod = ((wide > 100).mean() * 100).reindex(common_mean.index).round(1)
print(pd.DataFrame({"Mean AQI": common_mean.round(2), "% days Moderate or worse": common_mod}))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].bar(common_mean.index, common_mean.values, color="#2a9d8f")
axes[0].set_title(f"Mean AQI on the same {len(wide)} dates")
axes[1].bar(common_mod.index, common_mod.values, color="#e76f51")
axes[1].set_title("Share of days Moderate or worse (%)")
for ax in axes:
    ax.tick_params(axis="x", rotation=30)
save("20_six_city_comparison")

six = df[df["City"].isin(SIX_CITIES)]
plt.figure(figsize=(10, 5))
sns.boxplot(data=six, x="City", y="AQI", order=common_mean.index, palette="Set3")
plt.title("AQI distribution of six cities (all observed days)")
save("21_boxplot_six_cities")

six_month = (six.assign(YM=six["Date"].dt.to_period("M").dt.to_timestamp())
             .groupby(["YM", "City"])["AQI"].mean().unstack())
six_month.plot(figsize=(12, 5))
plt.title("Monthly mean AQI of six cities")
plt.ylabel("Mean AQI")
save("22_six_city_monthly_line")

pair = blr[["PM10", "AQI", "Bucket_Calc"]].dropna()
r_pm10 = pair["PM10"].corr(pair["AQI"])
plt.figure(figsize=(9, 6))
sns.scatterplot(data=pair, x="PM10", y="AQI", hue="Bucket_Calc", hue_order=BUCKET_ORDER,
                palette=BUCKET_COLORS, alpha=0.6, s=22, edgecolor=None)
sns.regplot(data=pair, x="PM10", y="AQI", scatter=False, color="black", line_kws={"linestyle": "--"})
plt.title(f"PM10 vs AQI - Bengaluru (r = {r_pm10:.3f}, n = {len(pair)})")
save("23_scatter_pm10_aqi")

pair2 = blr[["PM2.5", "AQI"]].dropna()
plt.figure(figsize=(8, 6))
sns.regplot(data=pair2, x="PM2.5", y="AQI", scatter_kws={"alpha": 0.35, "s": 15},
            line_kws={"color": "red"})
plt.title(f"PM2.5 vs AQI - Bengaluru (r = {pair2['PM2.5'].corr(pair2['AQI']):.3f})")
save("24_scatter_pm25_aqi")

pair3 = blr[["PM10", "PM2.5"]].dropna()
plt.figure(figsize=(8, 6))
sns.regplot(data=pair3, x="PM10", y="PM2.5", scatter_kws={"alpha": 0.35, "s": 15},
            line_kws={"color": "red"})
plt.title(f"PM10 vs PM2.5 - Bengaluru (r = {pair3['PM10'].corr(pair3['PM2.5']):.3f})")
save("25_scatter_pm10_pm25")

pair["PM10_bin"] = pd.cut(pair["PM10"], bins=np.arange(0, 401, 20))
bin_tbl = pair.groupby("PM10_bin", observed=True)["AQI"].agg(["mean", "count"])
bin_tbl = bin_tbl[bin_tbl["count"] >= 20]
print("\nMean AQI by PM10 bin:\n", bin_tbl.round(1))

plt.figure(figsize=(10, 5))
plt.plot([str(i) for i in bin_tbl.index], bin_tbl["mean"], marker="o", color="#2a9d8f")
plt.xticks(rotation=45)
plt.title("Mean AQI by PM10 concentration (bins with >= 20 pairs)")
plt.ylabel("Mean AQI")
save("26_mean_aqi_by_pm10_bin")

corr_aqi = pd.Series({c: blr[c].corr(blr["AQI"]) for c in MAIN_POLL}).sort_values()
print("\nCorrelation with AQI:\n", corr_aqi.round(3))

plt.figure(figsize=(8, 5))
ax = sns.barplot(x=corr_aqi.index, y=corr_aqi.values, color="#2a9d8f")
for i, v in enumerate(corr_aqi.values):
    ax.text(i, v + 0.01, f"{v:.2f}", ha="center")
plt.title("Pollutant correlation with AQI (Bengaluru)")
plt.ylabel("Pearson r")
save("27_corr_with_aqi")

sns.pairplot(blr[["AQI", "PM2.5", "PM10", "NO2", "O3"]].dropna(),
             corner=True, plot_kws={"alpha": 0.4, "s": 12})
plt.savefig("outputs/28_pairplot.png", dpi=120)
plt.show()

corr_cols = ["AQI"] + MAIN_POLL
corr = blr[corr_cols].corr()
plt.figure(figsize=(8, 6.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            vmin=-1, vmax=1, linewidths=0.5, square=True)
plt.title("Pairwise correlations - Bengaluru (Xylene excluded: 100% missing)")
save("29_heatmap_correlation")

mask = np.triu(np.ones_like(corr, dtype=bool))
plt.figure(figsize=(8, 6.5))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            vmin=-1, vmax=1, linewidths=0.5, square=True)
plt.title("Correlation heatmap (lower triangle)")
save("30_heatmap_correlation_triangle")

pairs = (corr.loc[MAIN_POLL, MAIN_POLL].where(np.tril(np.ones((6, 6), dtype=bool), -1))
         .stack().sort_values(ascending=False))
print("\nStrongest pollutant pairs:\n", pairs.head(5).round(3))

plt.figure(figsize=(8, 4.5))
top = pairs.head(5).sort_values()
plt.barh([f"{a} - {b}" for a, b in top.index], top.values, color="#457b9d")
for i, v in enumerate(top.values):
    plt.text(v + 0.005, i, f"{v:.2f}", va="center")
plt.title("Strongest pollutant-pollutant correlations")
plt.xlabel("Pearson r")
save("31_top_pollutant_pairs")

season_poll = (blr.groupby("Season")[["PM10", "PM2.5", "NO2", "O3"]].mean()
               .reindex(SEASON_ORDER).round(2))
print("\nMean pollutant by season:\n", season_poll)
print("Mean CO by season:\n", blr.groupby("Season")["CO"].mean().reindex(SEASON_ORDER).round(2))

season_poll.plot(kind="bar", figsize=(10, 5), colormap="viridis")
plt.title("Mean pollutant concentration by season - Bengaluru")
plt.ylabel("Concentration")
plt.xticks(rotation=0)
save("32_season_pollutants")

plt.figure(figsize=(7, 4.5))
sns.heatmap(season_poll, annot=True, fmt=".1f", cmap="YlOrRd")
plt.title("Seasonal pollutant means (heatmap)")
save("33_heatmap_season_pollutants")

window = df[(df["City"].isin(SIX_CITIES)) & (df["Year"].isin([2019, 2020])) &
            (((df["Month"] == 3) & (df["Date"].dt.day >= 25)) |
             (df["Month"].isin([4, 5])))]
lock = window.groupby(["City", "Year"])["AQI"].mean().unstack().round(2)
lock = lock.reindex(["Bengaluru", "Chennai", "Hyderabad", "Mumbai", "Kolkata", "Delhi"])
print("\nMean AQI, 25 Mar - 31 May:\n", lock)

lock.plot(kind="bar", figsize=(10, 5), color=["#e76f51", "#2a9d8f"])
plt.title("Mean daily AQI, 25 March - 31 May")
plt.ylabel("Mean AQI")
plt.xticks(rotation=0)
save("34_lockdown_2019_vs_2020")

b = blr[(blr["Year"].isin([2019, 2020])) &
        (((blr["Month"] == 3) & (blr["Date"].dt.day >= 25)) | (blr["Month"].isin([4, 5])))]
print("\nBengaluru pollutant means in window:\n",
      b.groupby("Year")[["PM10", "PM2.5", "NO2"]].mean().round(1))
print("Bengaluru days per category in window:\n",
      b.groupby(["Year", "Bucket_Calc"]).size().unstack(fill_value=0))

def summarize(s):
    s = s.dropna()
    mode = s.mode().iloc[0]
    return pd.Series({
        "Observed AQI values": len(s),
        "Mean": round(s.mean(), 2),
        "Median": s.median(),
        "Mode (days)": f"{mode:.0f} ({(s == mode).sum()})",
        "Std deviation": round(s.std(), 2),
        "Min / Max": f"{s.min():.0f} / {s.max():.0f}",
        "Q1 / Q3": f"{s.quantile(.25):.0f} / {s.quantile(.75):.0f}",
        "Skewness": round(s.skew(), 2),
    })

summary_tbl = pd.DataFrame({"Bengaluru": summarize(blr["AQI"]),
                            "All cities": summarize(df["AQI"])})
print("\n===== STATISTICAL SUMMARY =====\n", summary_tbl)
summary_tbl.to_csv("outputs/statistical_summary.csv")

print("\nDone. All plots and the clean CSV are saved in the 'outputs' folder.")
