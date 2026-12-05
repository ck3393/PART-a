"""Download, clean, and combine the 11 LinkedIn Job Postings CSVs."""
import argparse
import json
import os
import sys
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

DATASET = "arshkon/linkedin-job-postings"
DEFAULT_FX_RATES = Path(__file__).with_name("fx_rates.csv")
FX_MAX_AGE = pd.Timedelta(days=7)
PERIOD_FACTORS = {
    "YEARLY": 1, "MONTHLY": 12, "BIWEEKLY": 26,
    "WEEKLY": 52, "DAILY": 260, "HOURLY": 2080,
}
SALARY_FIELDS = (
    "job_id", "currency", "compensation_type", "pay_period",
    "min_salary", "med_salary", "max_salary",
)
TABLES = {
    "postings": (*SALARY_FIELDS, "company_id", "title", "description", "location",
                 "listed_time", "applies", "views"),
    "companies": ("company_id", "name"),
    "company_industries": ("company_id", "industry"),
    "company_specialities": ("company_id", "speciality"),
    "employee_counts": ("company_id", "employee_count", "follower_count", "time_recorded"),
    "benefits": ("job_id", "type"),
    "salaries": SALARY_FIELDS,
    "job_industries": ("job_id", "industry_id"),
    "job_skills": ("job_id", "skill_abr"),
    "industries": ("industry_id", "industry_name"),
    "skills": ("skill_abr", "skill_name"),
}
OPTIONAL_SOURCE_COLUMNS = {
    "postings": (
        "company_name", "formatted_work_type", "work_type", "formatted_experience_level",
        "remote_allowed", "sponsored",
    ),
    "companies": ("company_size", "country"),
}
MASTER_COLUMNS = (
    "job_id", "title", "description", "location", "work_type", "seniority",
    "remote_allowed", "sponsored", "listed_at",
    "company_id", "company_name", "company_size", "company_country",
    "employee_count", "follower_count", "company_counts_recorded_at", "company_counts_timing",
    "job_industries", "company_industries", "company_specialities", "job_skills", "benefits",
    "annual_salary_usd", "listed_currency", "salary_pay_period",
    "applies", "views", "apply_rate",
)
IDENTIFIER_COLUMNS = {"job_id", "company_id", "industry_id"}


def read_tables(paths, opener):
    by_name = {}
    for path in paths:
        by_name.setdefault(path.name, []).append(path)
    tables = {}
    for name, required in TABLES.items():
        matches = by_name.get(f"{name}.csv", [])
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {name}.csv, found {len(matches)}. "
                             "Use the complete Kaggle download.")
        optional = OPTIONAL_SOURCE_COLUMNS.get(name, ())
        selected = set(required).union(optional)
        with opener(matches[0]) as stream:
            frame = pd.read_csv(
                stream,
                dtype="string",
                keep_default_na=False,
                usecols=lambda column: column in selected,
            )
        missing = set(required) - set(frame)
        if missing:
            raise ValueError(f"{matches[0]} is missing columns {sorted(missing)}.")
        for column in optional:
            if column not in frame:
                frame[column] = pd.Series(pd.NA, index=frame.index, dtype="string")
        for column in frame:
            values = frame[column].str.strip().replace("", pd.NA)
            if column in IDENTIFIER_COLUMNS:
                # Some integer IDs are exported with a decimal suffix.
                values = values.str.replace(r"^(\d+)\.0+$", r"\1", regex=True)
            frame[column] = values
        tables[name] = frame
    return tables


def load_tables(source):
    if source.is_dir():
        return read_tables(source.rglob("*.csv"), lambda path: path.open("rb"))
    if source.is_file() and source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            return read_tables(
                (PurePosixPath(item.filename) for item in archive.infolist() if not item.is_dir()),
                lambda path: archive.open(str(path)),
            )
    raise ValueError(f"Source must be a Kaggle ZIP archive or an extracted folder: {source}")


def number(values):
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def nonnegative_count(values):
    counts = number(values)
    return counts.where(counts.ge(0) & counts.lt(2**63) & counts.mod(1).eq(0)).astype("Int64")


def nullable_boolean(values):
    return values.str.lower().map({
        "1": True, "1.0": True, "true": True,
        "0": False, "0.0": False, "false": False,
    }).astype("boolean")


def timestamp(values):
    numeric = number(values)
    # Posting and company tables can use different epoch units.
    milliseconds = numeric.abs().ge(100_000_000_000)
    millis = pd.to_datetime(numeric.where(milliseconds), unit="ms", utc=True, errors="coerce")
    seconds = pd.to_datetime(numeric.where(~milliseconds), unit="s", utc=True, errors="coerce")
    return millis.fillna(seconds).astype("datetime64[ns, UTC]")


def unique_rows(frame, key):
    return frame.dropna(subset=[key]).drop_duplicates(key, keep="first")


def aggregate(frame, key, value, output):
    pairs = frame[[key, value]].dropna().drop_duplicates().sort_values([key, value])
    return pairs.groupby(key, sort=False)[value].agg(
        lambda values: json.dumps(values.tolist(), ensure_ascii=False)
    ).rename(output).reset_index()


def mapped_labels(links, mapping, key, label, fallback_prefix):
    merged = links.merge(unique_rows(mapping, key), on=key, how="left", validate="many_to_one")
    merged[label] = merged[label].fillna(fallback_prefix + merged[key])
    return merged


def salary_candidates(frame, source):
    result = frame[["job_id", "currency", "compensation_type", "pay_period"]].copy()
    for column in ("currency", "compensation_type", "pay_period"):
        result[column] = result[column].str.upper()
    low, median, high = (number(frame[column]) for column in
                         ("min_salary", "med_salary", "max_salary"))
    valid_range = (low.gt(0) & high.ge(low)).fillna(False)
    valid_median = (
        median.gt(0) & (low.isna() | median.ge(low)) & (high.isna() | median.le(high))
    ).fillna(False)
    amount = median.where(valid_median, (low / 2 + high / 2).where(valid_range))
    factor = result["pay_period"].map(PERIOD_FACTORS)
    eligible = result["currency"].notna() & (
        result["compensation_type"].eq("BASE_SALARY").fillna(False)
        | result["compensation_type"].isna()
    )
    result["annual_salary_local"] = (
        (amount * factor).where(eligible).replace([np.inf, -np.inf], np.nan)
    )
    result["salary_source"] = source
    return result.dropna(subset=["job_id", "annual_salary_local"]).drop_duplicates()


def choose_salary(postings, salaries):
    primary = salary_candidates(postings, "postings")
    fallback = salary_candidates(salaries, "salaries")
    candidates = pd.concat([primary, fallback], ignore_index=True)
    candidates = candidates.merge(
        postings[["job_id", "listed_currency"]], on="job_id", validate="many_to_one"
    )
    candidates = candidates.loc[candidates["currency"].eq(candidates["listed_currency"])]
    value = "annual_salary_local"
    counts_within_source = candidates.groupby(["job_id", "salary_source"])[value].transform("nunique")
    best = unique_rows(candidates.loc[counts_within_source.eq(1)], "job_id")
    return best[["job_id", value, "pay_period"]].rename(columns={"pay_period": "salary_pay_period"})


def load_fx_rates(path):
    rates = pd.read_csv(path, usecols=["date", "currency", "usd_per_unit"], dtype="string")
    rates["rate_date"] = pd.to_datetime(rates.pop("date"), format="%Y-%m-%d", utc=True)
    rates["listed_currency"] = rates.pop("currency").str.strip().str.upper()
    rates["usd_per_unit"] = number(rates["usd_per_unit"])
    keys = ["rate_date", "listed_currency"]
    valid = (
        rates["rate_date"].notna() & rates["listed_currency"].str.fullmatch("[A-Z]{3}")
        & rates["usd_per_unit"].gt(0)
    ).fillna(False)
    if rates.empty or not valid.all() or rates.duplicated(keys).any():
        raise ValueError("FX rates must have valid dates, three-letter currencies, "
                         "positive rates, and unique date/currency pairs.")
    return rates.sort_values("rate_date")


def convert_salaries_to_usd(postings, fx_rates_path):
    foreign = postings["listed_currency"].ne("USD")
    annual_usd = postings["annual_salary_local"].astype("Float64").where(~foreign)
    candidates = postings.loc[
        foreign, ["job_id", "listed_currency", "listed_at", "annual_salary_local"]
    ].dropna(subset=["listed_at"])
    if not candidates.empty:
        candidates["posting_date"] = candidates.pop("listed_at").dt.normalize()
        matched = pd.merge_asof(
            candidates.sort_values("posting_date"), load_fx_rates(fx_rates_path),
            by="listed_currency", left_on="posting_date", right_on="rate_date",
            direction="backward", tolerance=FX_MAX_AGE,
        )
        converted = (matched["annual_salary_local"] * matched["usd_per_unit"]).round(2)
        converted = converted.where(converted.gt(0)).replace([np.inf, -np.inf], np.nan)
        converted.index = matched["job_id"]
        annual_usd = annual_usd.fillna(postings["job_id"].map(converted))
    missing_rates = annual_usd.isna() & foreign
    if missing_rates.any():
        currencies = ", ".join(sorted(postings.loc[missing_rates, "listed_currency"].unique()))
        print(f"Postings excluded because no usable dated FX conversion was available: "
              f"{missing_rates.sum():,} ({currencies})", file=sys.stderr)
    return annual_usd


def merge_company_counts(master, history):
    snapshots = history.dropna(subset=["company_id"]).copy()
    snapshots["company_counts_recorded_at"] = timestamp(snapshots.pop("time_recorded"))
    for column in ("employee_count", "follower_count"):
        snapshots[column] = nonnegative_count(snapshots[column])
    snapshots = snapshots.dropna(subset=["employee_count", "follower_count"], how="all")
    recorded_at = "company_counts_recorded_at"
    snapshots = snapshots.sort_values(recorded_at, kind="stable")
    dated = snapshots.dropna(subset=[recorded_at]).drop_duplicates(
        ["company_id", recorded_at], keep="first"
    )
    # Prefer the most recent available snapshot at or before the posting.
    jobs = master[["job_id", "company_id", "listed_at"]].dropna(
        subset=["company_id", "listed_at"]
    ).sort_values("listed_at", kind="stable")
    comparable = pd.merge_asof(
        jobs, dated, left_on="listed_at", right_on=recorded_at,
        by="company_id", direction="backward",
    ).dropna(subset=[recorded_at])
    comparable["company_counts_timing"] = "at_or_before_posting"

    # Retain a fallback for descriptive work and expose its timing.
    latest = unique_rows(snapshots.sort_values(recorded_at, ascending=False, kind="stable"),
                         "company_id")
    other_jobs = master.loc[
        master["company_id"].notna() & ~master["job_id"].isin(comparable["job_id"]),
        ["job_id", "company_id", "listed_at"],
    ]
    fallback = other_jobs.merge(latest, on="company_id", how="inner", validate="many_to_one")
    fallback["company_counts_timing"] = np.select(
        [fallback[recorded_at].isna(), fallback["listed_at"].isna()],
        ["snapshot_date_missing", "posting_date_missing"],
        default="after_posting",
    )
    counts = pd.concat([comparable, fallback], ignore_index=True)
    return master.merge(
        counts.drop(columns=["company_id", "listed_at"]),
        on="job_id", how="left", validate="one_to_one",
    )


def join_tables(tables):
    """Clean source fields and join the tables at one row per posting."""
    postings = tables["postings"]
    master = postings.assign(listed_at=timestamp(postings["listed_time"]))
    master = unique_rows(master.sort_values("listed_at", ascending=False, kind="stable"),
                         "job_id").copy()
    if master.empty:
        raise ValueError("No postings with a job ID were found.")
    master["location"] = (master["location"].str.replace(r"\s+", " ", regex=True)
                          .str.replace(r"\s*,\s*", ", ", regex=True))
    work_type = master["formatted_work_type"].fillna(master["work_type"])
    master["work_type"] = work_type.str.lower().str.replace(r"[ _]+", "-", regex=True)
    master["seniority"] = (master["formatted_experience_level"].str.lower()
                           .str.replace(r"\s+", " ", regex=True))
    master["remote_allowed"] = nullable_boolean(master["remote_allowed"]).fillna(False)
    master["sponsored"] = nullable_boolean(master["sponsored"])
    for column in ("applies", "views"):
        master[column] = nonnegative_count(master[column])
    valid_rate = master["views"].gt(0) & master["applies"].le(master["views"])
    master["apply_rate"] = (master["applies"] / master["views"]).where(valid_rate)

    master["listed_currency"] = master["currency"].str.upper()
    best_salary = choose_salary(master, tables["salaries"])
    master = master.merge(best_salary, on="job_id", how="left", validate="one_to_one")

    companies = unique_rows(tables["companies"], "company_id")
    companies = companies.rename(columns={
        column: f"company_{column.removeprefix('company_')}"
        for column in companies if column != "company_id"
    })
    master = master.merge(
        companies, on="company_id", how="left", validate="many_to_one",
        suffixes=("", "_from_profile"),
    )
    if "company_name_from_profile" in master:
        master["company_name"] = master["company_name"].fillna(
            master.pop("company_name_from_profile")
        )
    master["company_size"] = nonnegative_count(master["company_size"])
    master = merge_company_counts(master, tables["employee_counts"])

    industry_links = mapped_labels(
        tables["job_industries"], tables["industries"],
        "industry_id", "industry_name", "Unknown industry ",
    )
    skill_links = mapped_labels(
        tables["job_skills"], tables["skills"], "skill_abr", "skill_name", ""
    )
    benefits = tables["benefits"]
    rollups = [
        (industry_links, "job_id", "industry_name", "job_industries"),
        (skill_links, "job_id", "skill_name", "job_skills"),
        (benefits, "job_id", "type", "benefits"),
        (tables["company_industries"], "company_id", "industry", "company_industries"),
        (tables["company_specialities"], "company_id", "speciality", "company_specialities"),
    ]
    for table, key, value, output in rollups:
        master = master.merge(
            aggregate(table, key, value, output), on=key, how="left", validate="many_to_one"
        )
        master[output] = master[output].fillna("[]")

    if len(master) != postings["job_id"].nunique() or not master["job_id"].is_unique:
        raise ValueError("Joining the source tables changed the set of posting IDs.")
    return master


def annualize_eligible_salaries(master, fx_rates_path=DEFAULT_FX_RATES):
    """Convert eligible postings to annual USD before applying salary limits."""
    retained = master.dropna(subset=[
        "seniority", "listed_currency", "annual_salary_local", "salary_pay_period", "applies", "views",
    ]).copy()
    retained["annual_salary_usd"] = convert_salaries_to_usd(retained, fx_rates_path)
    return retained


def select_master_rows(annualized):
    """Keep salaries within the project limits and return the master schema."""
    in_salary_range = annualized["annual_salary_usd"].between(10_000, 1_000_000, inclusive="both")
    return (annualized.loc[in_salary_range.fillna(False), list(MASTER_COLUMNS)]
            .sort_values("job_id").reset_index(drop=True))


def integrate(tables, fx_rates_path=DEFAULT_FX_RATES):
    master = join_tables(tables)
    annualized = annualize_eligible_salaries(master, fx_rates_path)
    return select_master_rows(annualized)


def save_csv(master, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    # Replace the final CSV only after the entire write succeeds.
    with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.",
                            suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        master.to_csv(temporary, index=False, encoding="utf-8-sig")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def download_dataset():
    try:
        import kagglehub
    except ImportError as error:
        raise ValueError("Install dependencies from requirements.txt or supply --source.") from error
    try:
        return Path(kagglehub.dataset_download(DATASET))
    except Exception as error:
        raise ValueError(
            f"Kaggle download failed ({type(error).__name__}). Download the full ZIP "
            f"from https://www.kaggle.com/datasets/{DATASET}/data and supply --source."
        ) from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Full Kaggle ZIP or extracted dataset folder")
    parser.add_argument("--output", type=Path, default=Path("linkedln dataset.csv"),
                        help="Destination CSV (default: linkedln dataset.csv)")
    parser.add_argument("--fx-rates", type=Path, default=DEFAULT_FX_RATES,
                        help="Historical exchange rates CSV (default: bundled ECB rates)")
    args = parser.parse_args()
    try:
        if args.output.suffix.lower() != ".csv" or args.output.name.lower() in {
            f"{name}.csv" for name in TABLES
        }:
            raise ValueError("Choose an output CSV name distinct from the source table names.")
        source = args.source if args.source is not None else download_dataset()
        tables = load_tables(source)
        master = integrate(tables, args.fx_rates)
        save_csv(master, args.output)
    except (BadZipFile, OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    print("Source table row counts:")
    for name, frame in tables.items():
        print(f"  {name}.csv: {len(frame):,}")
    missing_id = int(tables["postings"]["job_id"].isna().sum())
    print(f"Missing posting IDs removed: {missing_id:,}")
    unique_ids = tables["postings"]["job_id"].nunique()
    print(f"Duplicate posting rows removed: {len(tables['postings']) - missing_id - unique_ids:,}")
    print(f"Postings excluded by eligibility filters: {unique_ids - len(master):,}")
    print(f"Postings with cleaned annual USD salary: {master['annual_salary_usd'].count():,}")
    print(f"Postings converted from non-USD currencies: {master['listed_currency'].ne('USD').sum():,}")
    print(f"Postings with matched company counts: {master['company_counts_timing'].count():,}")
    print(f"Saved {len(master):,} unique postings to {args.output.resolve()}")
    preview = ["job_id", "title", "location", "annual_salary_usd",
               "applies", "views", "employee_count", "follower_count"]
    print(master[preview].head(8).to_string(index=False, max_colwidth=36))


if __name__ == "__main__":
    main()
