import pandas as pd
import seaborn as sns

import air_quality_analysis as aqa
from air_quality_analysis import (
    DATA_FILE,
    FIG_DIR,
    preprocess,
    transform,
    descriptive_stats,
    inferential_stats,
    correlation_analysis,
    regression_model,
)


def main():
    if aqa.SAVE_PLOTS:
        FIG_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    df = pd.read_csv(DATA_FILE)
    print(f"Loaded {len(df)} rows and {df.shape[1]} columns")

    df = preprocess(df)
    df = transform(df)
    summary = descriptive_stats(df)
    city_tests, season_tests = inferential_stats(df)
    corr, pearson = correlation_analysis(df)
    r2, mae, coefs = regression_model(df)
    if aqa.SAVE_PLOTS:
        print(f"\nFigures saved in: {FIG_DIR}")
    return {"df": df, "summary": summary, "city_tests": city_tests, "season_tests": season_tests,
            "corr": corr, "pearson": pearson, "r2": r2, "mae": mae, "coefs": coefs}


if __name__ == "__main__":
    main()
