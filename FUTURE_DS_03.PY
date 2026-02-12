import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FILES = {
    "Oct-2019": "2019-Oct.csv",
    "Nov-2019": "2019-Nov.csv",
}

CHUNKSIZE = 500_000
TOP_N = 10
BITMAP_SIZE = 20_000_000
OUTPUT_DIR = Path("analysis_output")


def linear_count_estimate(bitmap: np.ndarray) -> int:
    zeros = int((~bitmap).sum())
    if zeros == 0:
        return int(bitmap.size)
    return int(-bitmap.size * math.log(zeros / bitmap.size))


def analyze_file(label: str, path: str) -> dict:
    events = {}
    revenue = 0.0
    user_bitmap = np.zeros(BITMAP_SIZE, dtype=bool)
    session_bitmap = np.zeros(BITMAP_SIZE, dtype=bool)
    missing_brand = 0
    total_rows = 0
    category_revenue = {}
    brand_revenue = {}
    daily_revenue = {}

    for chunk in pd.read_csv(path, chunksize=CHUNKSIZE):
        total_rows += len(chunk)
        chunk["event_type"] = chunk["event_type"].astype(str)
        chunk["price"] = pd.to_numeric(chunk["price"], errors="coerce").fillna(0.0)
        chunk["brand"] = chunk["brand"].fillna("Unknown")
        chunk["category_code"] = chunk["category_code"].fillna("Unknown")
        chunk["event_date"] = pd.to_datetime(chunk["event_time"], errors="coerce").dt.date

        event_counts = chunk["event_type"].value_counts().to_dict()
        for key, value in event_counts.items():
            events[key] = events.get(key, 0) + int(value)

        user_hash = pd.util.hash_pandas_object(
            chunk["user_id"].dropna().astype("int64"), index=False
        ).to_numpy(dtype="uint64")
        user_bitmap[user_hash % BITMAP_SIZE] = True

        session_hash = pd.util.hash_pandas_object(
            chunk["user_session"].dropna().astype(str), index=False
        ).to_numpy(dtype="uint64")
        session_bitmap[session_hash % BITMAP_SIZE] = True
        missing_brand += int((chunk["brand"] == "Unknown").sum())

        purchases = chunk[chunk["event_type"] == "purchase"]
        purchase_revenue = float(purchases["price"].sum())
        revenue += purchase_revenue

        cat_agg = purchases.groupby("category_code")["price"].sum()
        for cat, val in cat_agg.items():
            category_revenue[cat] = category_revenue.get(cat, 0.0) + float(val)

        brand_agg = purchases.groupby("brand")["price"].sum()
        for brand, val in brand_agg.items():
            brand_revenue[brand] = brand_revenue.get(brand, 0.0) + float(val)

        day_agg = purchases.groupby("event_date")["price"].sum()
        for day, val in day_agg.items():
            if pd.isna(day):
                continue
            daily_revenue[day] = daily_revenue.get(day, 0.0) + float(val)

    purchases_count = events.get("purchase", 0)
    carts_count = events.get("cart", 0)
    views_count = events.get("view", 0)
    purchase_rate_vs_views = (purchases_count / views_count * 100) if views_count else 0.0
    purchase_rate_vs_carts = (purchases_count / carts_count * 100) if carts_count else 0.0

    top_categories = (
        pd.Series(category_revenue).sort_values(ascending=False).head(TOP_N).round(2)
        if category_revenue
        else pd.Series(dtype="float64")
    )
    top_brands = (
        pd.Series(brand_revenue).sort_values(ascending=False).head(TOP_N).round(2)
        if brand_revenue
        else pd.Series(dtype="float64")
    )
    daily_series = (
        pd.Series(daily_revenue).sort_index().round(2)
        if daily_revenue
        else pd.Series(dtype="float64")
    )

    return {
        "label": label,
        "total_rows": total_rows,
        "events": events,
        "total_revenue": revenue,
        "unique_users_est": linear_count_estimate(user_bitmap),
        "unique_sessions_est": linear_count_estimate(session_bitmap),
        "missing_brand": missing_brand,
        "purchase_rate_vs_views": purchase_rate_vs_views,
        "purchase_rate_vs_carts": purchase_rate_vs_carts,
        "top_categories": top_categories,
        "top_brands": top_brands,
        "daily_revenue": daily_series,
    }


def print_report(r: dict) -> None:
    print(f"\n{'=' * 70}")
    print(f"Month: {r['label']}")
    print(f"{'=' * 70}")
    print(f"Total Rows                : {r['total_rows']:,}")
    print(f"Unique Users (est.)       : {r['unique_users_est']:,}")
    print(f"Unique Sessions (est.)    : {r['unique_sessions_est']:,}")
    print(f"Missing Brand Rows        : {r['missing_brand']:,}")
    print(f"Total Revenue (purchase)  : {r['total_revenue']:,.2f}")
    print("\nEvent Counts:")
    for k, v in sorted(r["events"].items()):
        print(f"  - {k:<10}: {v:,}")
    print(f"Purchase/View Rate (%)    : {r['purchase_rate_vs_views']:.2f}")
    print(f"Purchase/Cart Rate (%)    : {r['purchase_rate_vs_carts']:.2f}")

    print(f"\nTop {TOP_N} Categories by Purchase Revenue:")
    if r["top_categories"].empty:
        print("  No category revenue data.")
    else:
        print(r["top_categories"].to_string())

    print(f"\nTop {TOP_N} Brands by Purchase Revenue:")
    if r["top_brands"].empty:
        print("  No brand revenue data.")
    else:
        print(r["top_brands"].to_string())

    if not r["daily_revenue"].empty:
        print("\nDaily Revenue Summary:")
        print(f"  Best Day Revenue        : {r['daily_revenue'].max():,.2f}")
        print(f"  Avg Daily Revenue       : {r['daily_revenue'].mean():,.2f}")
        print(f"  Days with Sales         : {r['daily_revenue'].shape[0]:,}")


def print_comparison(oct_report: dict, nov_report: dict) -> None:
    print(f"\n{'=' * 70}")
    print("Month-over-Month Comparison (Nov vs Oct)")
    print(f"{'=' * 70}")

    def pct_change(new: float, old: float) -> float:
        return ((new - old) / old * 100) if old else 0.0

    print(
        f"Rows Change (%)           : {pct_change(nov_report['total_rows'], oct_report['total_rows']):.2f}"
    )
    print(
        f"Revenue Change (%)        : {pct_change(nov_report['total_revenue'], oct_report['total_revenue']):.2f}"
    )
    print(
        f"Users Change (%)          : {pct_change(nov_report['unique_users_est'], oct_report['unique_users_est']):.2f}"
    )
    print(
        f"Sessions Change (%)       : {pct_change(nov_report['unique_sessions_est'], oct_report['unique_sessions_est']):.2f}"
    )
    print(
        f"Purchase/View Change (pp) : {nov_report['purchase_rate_vs_views'] - oct_report['purchase_rate_vs_views']:.2f}"
    )
    print(
        f"Purchase/Cart Change (pp) : {nov_report['purchase_rate_vs_carts'] - oct_report['purchase_rate_vs_carts']:.2f}"
    )


def save_outputs(results: list[dict]) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    summary_rows = []
    for r in results:
        summary_rows.append(
            {
                "month": r["label"],
                "total_rows": r["total_rows"],
                "unique_users_est": r["unique_users_est"],
                "unique_sessions_est": r["unique_sessions_est"],
                "missing_brand_rows": r["missing_brand"],
                "purchase_revenue": round(r["total_revenue"], 2),
                "view_events": r["events"].get("view", 0),
                "cart_events": r["events"].get("cart", 0),
                "purchase_events": r["events"].get("purchase", 0),
                "purchase_view_rate_pct": round(r["purchase_rate_vs_views"], 4),
                "purchase_cart_rate_pct": round(r["purchase_rate_vs_carts"], 4),
            }
        )

        r["top_categories"].rename("revenue").to_csv(
            OUTPUT_DIR / f"{r['label']}_top_categories.csv", header=True
        )
        r["top_brands"].rename("revenue").to_csv(
            OUTPUT_DIR / f"{r['label']}_top_brands.csv", header=True
        )
        r["daily_revenue"].rename("revenue").to_csv(
            OUTPUT_DIR / f"{r['label']}_daily_revenue.csv", header=True
        )

    pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / "monthly_summary.csv", index=False)

    if len(results) >= 2:
        oct_report = results[0]
        nov_report = results[1]
        comparison = pd.DataFrame(
            [
                {
                    "metric": "rows_change_pct",
                    "value": (
                        ((nov_report["total_rows"] - oct_report["total_rows"]) / oct_report["total_rows"] * 100)
                        if oct_report["total_rows"]
                        else 0.0
                    ),
                },
                {
                    "metric": "revenue_change_pct",
                    "value": (
                        ((nov_report["total_revenue"] - oct_report["total_revenue"]) / oct_report["total_revenue"] * 100)
                        if oct_report["total_revenue"]
                        else 0.0
                    ),
                },
                {
                    "metric": "users_change_pct",
                    "value": (
                        ((nov_report["unique_users_est"] - oct_report["unique_users_est"]) / oct_report["unique_users_est"] * 100)
                        if oct_report["unique_users_est"]
                        else 0.0
                    ),
                },
                {
                    "metric": "sessions_change_pct",
                    "value": (
                        ((nov_report["unique_sessions_est"] - oct_report["unique_sessions_est"]) / oct_report["unique_sessions_est"] * 100)
                        if oct_report["unique_sessions_est"]
                        else 0.0
                    ),
                },
                {
                    "metric": "purchase_view_change_pp",
                    "value": nov_report["purchase_rate_vs_views"] - oct_report["purchase_rate_vs_views"],
                },
                {
                    "metric": "purchase_cart_change_pp",
                    "value": nov_report["purchase_rate_vs_carts"] - oct_report["purchase_rate_vs_carts"],
                },
            ]
        )
        comparison.to_csv(OUTPUT_DIR / "oct_vs_nov_comparison.csv", index=False)


def save_charts(results: list[dict]) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    summary_df = pd.DataFrame(
        [
            {"month": r["label"], "purchase_revenue": r["total_revenue"]}
            for r in results
        ]
    )
    if not summary_df.empty:
        plt.figure(figsize=(6, 4))
        plt.bar(summary_df["month"], summary_df["purchase_revenue"], color=["#2E86DE", "#E67E22"])
        plt.title("Purchase Revenue by Month")
        plt.xlabel("Month")
        plt.ylabel("Revenue")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "revenue_by_month.png", dpi=150)
        plt.close()

    for r in results:
        if not r["top_categories"].empty:
            top_cat = r["top_categories"].sort_values(ascending=True)
            plt.figure(figsize=(8, 5))
            plt.barh(top_cat.index.astype(str), top_cat.values, color="#27AE60")
            plt.title(f"Top Categories by Revenue - {r['label']}")
            plt.xlabel("Revenue")
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / f"{r['label']}_top_categories.png", dpi=150)
            plt.close()

        if not r["daily_revenue"].empty:
            daily = r["daily_revenue"]
            plt.figure(figsize=(9, 4))
            plt.plot(daily.index.astype(str), daily.values, color="#8E44AD", linewidth=1.8)
            plt.title(f"Daily Purchase Revenue - {r['label']}")
            plt.xlabel("Date")
            plt.ylabel("Revenue")
            plt.xticks(rotation=45, ha="right")
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / f"{r['label']}_daily_revenue.png", dpi=150)
            plt.close()


if __name__ == "__main__":
    results = [analyze_file(label, path) for label, path in FILES.items()]
    for report in results:
        print_report(report)
    print_comparison(results[0], results[1])
    save_outputs(results)
    save_charts(results)
    print(f"\nSaved CSV and chart outputs in: {OUTPUT_DIR.resolve()}")
