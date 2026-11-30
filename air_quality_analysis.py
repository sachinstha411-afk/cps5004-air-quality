from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "AirQuality-Health-UK.csv"
FIG_DIR = BASE_DIR / "figures"
SHOW_PLOTS = True
SHOW_SECONDS = None
SAVE_PLOTS = False

POLLUTANTS = ["PM2.5", "NO2", "O3"]
SEASONS = ["Winter", "Spring", "Summer", "Autumn"]
WEIGHTS = {"PM2.5": 0.5, "NO2": 0.3, "O3": 0.2}
ALPHA = 0.05


def heading(title):
    print("\n" + "=" * 70 + "\n" + title.upper() + "\n" + "=" * 70)


def save_plot(name):
    plt.tight_layout()
    if SAVE_PLOTS:
        plt.savefig(FIG_DIR / name, dpi=150)
    if SHOW_PLOTS:
        plt.gcf().canvas.manager.set_window_title(name)
        if SHOW_SECONDS:
            plt.show(block=False)
            plt.pause(SHOW_SECONDS)
        else:
            plt.show()
    plt.close()


def get_season(month):
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


def preprocess(df):
    heading("1. Data pre-processing")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.drop_duplicates(subset=["City", "Date"]).reset_index(drop=True)
    print("Missing values in the original data:", int(df.isna().sum().sum()))

    for col in POLLUTANTS:
        df.loc[df[col] < 0, col] = np.nan
    print("Negative readings set to missing:", df[POLLUTANTS].isna().sum().to_dict())

    num_cols = df.select_dtypes("number").columns
    df[num_cols] = df.groupby("City")[num_cols].transform(lambda s: s.fillna(s.median()))
    print("Missing values after filling with city median:", int(df.isna().sum().sum()))

    print("\nOutliers (IQR rule) capped:")
    for col in POLLUTANTS + ["Temperature", "Humidity", "Hospital_Admissions"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        n_out = ((df[col] < low) | (df[col] > high)).sum()
        df[col] = df[col].clip(low, high)
        print(f"  {col:<20} {n_out:>3} outliers, limits [{low:.2f}, {high:.2f}]")

    df["Month"] = df["Date"].dt.month
    derived = df["Month"].apply(get_season)
    print("\nRows where the given Season does not match the date:", (derived != df["Season"]).sum())
    df["Season"] = derived

    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df[POLLUTANTS + ["Hospital_Admissions"]])
    plt.title("Pollutants and admissions after outlier capping")
    save_plot("01_boxplot_after_cleaning.png")
    return df


def transform(df):
    heading("2. Data transformation")
    df["Pollution_Index"] = sum(df[p] * w for p, w in WEIGHTS.items())
    df["Admissions_per_100k"] = df["Hospital_Admissions"] / df["Population"] * 100000

    dummies = pd.get_dummies(df[["City", "Season"]], dtype=int)
    df = pd.concat([df, dummies], axis=1)
    print("One-hot encoded columns:", list(dummies.columns))

    cols = ["Pollution_Index", "Temperature", "Humidity"]
    df[[c + "_norm" for c in cols]] = MinMaxScaler().fit_transform(df[cols])
    df[[c + "_std" for c in cols]] = StandardScaler().fit_transform(df[cols])
    print("\nNormalised (0 to 1) and standardised (mean 0, std 1) columns:")
    print(df[[c + s for c in cols for s in ("_norm", "_std")]].describe().loc[["mean", "std", "min", "max"]].round(3))
    return df


def descriptive_stats(df):
    heading("3. Descriptive statistics")
    cols = POLLUTANTS + ["Pollution_Index", "Hospital_Admissions", "Admissions_per_100k"]
    summary = df[cols].agg(["mean", "median", "std", "min", "max"]).T
    summary["IQR"] = df[cols].quantile(0.75) - df[cols].quantile(0.25)
    summary["skewness"] = df[cols].skew()
    print(summary.round(3))

    print("\nMean by city:")
    print(df.groupby("City")[cols].mean().round(2))
    print("\nMean by season:")
    print(df.groupby("Season")[cols].mean().reindex(SEASONS).round(2))
    print(f"\nDays above WHO 24-hour guideline: PM2.5 > 15 = {(df['PM2.5'] > 15).mean():.1%}, "
          f"NO2 > 25 = {(df['NO2'] > 25).mean():.1%}")

    plt.figure(figsize=(9, 5))
    sns.histplot(df["Pollution_Index"], bins=30, kde=True)
    plt.axvline(df["Pollution_Index"].mean(), color="red", linestyle="--", label="Mean")
    plt.title(f"Distribution of Pollution Index (skewness = {df['Pollution_Index'].skew():.3f})")
    plt.legend()
    save_plot("02_histogram_pollution_index.png")

    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df, x="Season", y="Hospital_Admissions", order=SEASONS)
    plt.title("Hospital Admissions by Season")
    save_plot("03_boxplot_admissions_by_season.png")

    monthly = df.groupby(["Month", "City"])[["Pollution_Index", "Admissions_per_100k"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.lineplot(data=monthly, x="Month", y="Pollution_Index", hue="City", marker="o", ax=axes[0])
    sns.lineplot(data=monthly, x="Month", y="Admissions_per_100k", hue="City", marker="o", ax=axes[1])
    axes[0].set_title("Monthly mean Pollution Index")
    axes[1].set_title("Monthly mean Admissions per 100k")
    save_plot("04_monthly_trends.png")
    return summary


def inferential_stats(df):
    heading("4. Inferential statistics (Welch t-tests, alpha = 0.05)")
    london, manchester = df[df["City"] == "London"], df[df["City"] == "Manchester"]
    city_rows = []
    for col in POLLUTANTS + ["Pollution_Index"]:
        t, p = stats.ttest_ind(london[col], manchester[col], equal_var=False)
        city_rows.append({"Variable": col, "London": london[col].mean(), "Manchester": manchester[col].mean(),
                          "t": t, "p": p, "Significant": p < ALPHA})
    city_tests = pd.DataFrame(city_rows)
    print("London vs Manchester:")
    print(city_tests.round(4).to_string(index=False))

    pairs = list(combinations(SEASONS, 2))
    season_rows = []
    for col in ["Pollution_Index", "NO2", "Hospital_Admissions"]:
        for s1, s2 in pairs:
            a, b = df.loc[df["Season"] == s1, col], df.loc[df["Season"] == s2, col]
            t, p = stats.ttest_ind(a, b, equal_var=False)
            p_adj = min(p * len(pairs), 1)
            season_rows.append({"Variable": col, "Pair": f"{s1} vs {s2}", "Mean A": a.mean(), "Mean B": b.mean(),
                                "t": t, "p": p, "p Bonferroni": p_adj, "Significant": p_adj < ALPHA})
    season_tests = pd.DataFrame(season_rows)
    print("\nPairwise season t-tests (Bonferroni-adjusted):")
    print(season_tests.round(4).to_string(index=False))
    return city_tests, season_tests


def correlation_analysis(df):
    heading("5. Correlation analysis (Pearson)")
    cols = POLLUTANTS + ["Pollution_Index", "Temperature", "Humidity", "Hospital_Admissions", "Admissions_per_100k"]
    corr = df[cols].corr()
    print(corr.round(3))

    rows = []
    for outcome in ["Hospital_Admissions", "Admissions_per_100k"]:
        for col in POLLUTANTS + ["Pollution_Index"]:
            r, p = stats.pearsonr(df[col], df[outcome])
            rows.append({"Pollutant": col, "Outcome": outcome, "r": r, "p": p})
    pearson = pd.DataFrame(rows)
    print("\nPollutants vs admissions:")
    print(pearson.to_string(index=False, float_format="{:.4g}".format))

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Pearson correlation heatmap")
    save_plot("05_correlation_heatmap.png")

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for ax, col in zip(axes, POLLUTANTS + ["Pollution_Index"]):
        sns.regplot(data=df, x=col, y="Hospital_Admissions", ax=ax, ci=None,
                    scatter_kws={"alpha": 0.3, "s": 10}, line_kws={"color": "red"})
        ax.set_title(f"{col} vs Admissions (r = {df[col].corr(df['Hospital_Admissions']):.3f})")
    save_plot("06_scatter_pollutants_vs_admissions.png")
    return corr, pearson


def regression_model(df):
    heading("6. Linear regression model")
    city_cols = [c for c in df.columns if c.startswith("City_")]
    season_cols = [c for c in df.columns if c.startswith("Season_")]
    features = POLLUTANTS + ["Temperature_std", "Humidity_std"] + city_cols[1:] + season_cols[1:]

    X_train, X_test, y_train, y_test = train_test_split(
        df[features], df["Hospital_Admissions"], test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2, mae = r2_score(y_test, y_pred), mean_absolute_error(y_test, y_pred)
    coefs = pd.Series(model.coef_, index=features).sort_values(key=abs, ascending=False)
    print(f"R squared = {r2:.4f}, MAE = {mae:.3f}")
    print(coefs.round(4).to_string())
    return r2, mae, coefs
