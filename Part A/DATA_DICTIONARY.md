# Part A master dataset

The master CSV contains one row per eligible LinkedIn posting from [the Kaggle source](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings/data). It uses an explicit set of columns. A blank cell means missing or ineligible under the cleaning rules. Multi-value tags are JSON arrays. An empty array means that no matching tag was reported.

## Fields by use

| Column or group | Meaning and use |
|---|---|
| `job_id` | Stable posting key for joining skill features and freezing an analysis split. Read it as text. |
| `title`, `description` | Job title and job-description text. Keep the description for Part B skill extraction and the optional TF-IDF comparison. Title can serve as a job-role label in descriptive analysis. |
| `location`, `work_type`, `seniority`, `remote_allowed` | Core grouping variables. Location whitespace and comma spacing are standardized without geocoding. Work type combines the two source formats. Seniority uses the source experience label in lowercase. The export maps source blanks to `False`; this category includes postings with no reported remote status. |
| `sponsored`, `listed_at` | Promotion flag and listing timestamp in UTC. These provide context for engagement. The listing timestamp alone does not measure observation duration or job closure. |
| `company_id`, `company_name`, `company_country`, `company_size` | Company join key, readable name, headquarters country, and LinkedIn size bucket. The country is for the company and may differ from the posting location. The size bucket is an ordinal category. |
| `employee_count`, `follower_count`, `company_counts_recorded_at`, `company_counts_timing` | Company snapshot context. Prefer the latest snapshot on or before posting. A fallback can be later or have a missing date. For timing-sensitive use, keep only `at_or_before_posting`. |
| `job_industries`, `company_industries`, `company_specialities` | Posting industry labels, company industries and company specialties. Prefer posting industries for job-level comparisons. A posting can have multiple industries, so count distinct jobs within each group. |
| `job_skills`, `benefits` | Reported skill labels and benefit tags. Skill labels supplement skill flags extracted from the description. Benefit tags can include inferred entries. |
| `annual_salary_usd` | Annualized advertised USD salary target. Use for salary comparisons, salary prediction labels, and as an explanatory variable for applicant interest. |
| `listed_currency`, `salary_pay_period` | The original posting currency and the pay period used to calculate the selected annualized salary. `annual_salary_usd` is denominated in USD even when the listed currency differs. |
| `applies`, `views`, `apply_rate` | Engagement outcomes for Part E. Counts are nonnegative whole numbers. The rate is applies divided by views for positive views and applies no greater than views. These are observed snapshot measures. |

## Analysis populations

Every exported row has a seniority label, an explicitly listed currency, a usable structured salary in that currency with a recognized pay period, and observed nonnegative integer application and view counts. A reported count of zero is eligible. Text-only compensation, vague pay descriptions, one-sided salary bounds without a usable median, and salaries without a usable pay period do not qualify. A usable structured salary can come from the posting table or the matching salary table. Non-USD salaries use the most recent ECB quote on or before the listing date in UTC, within seven calendar days. Postings with no usable quote are excluded. The retained sample represents postings that report these fields.

- **Salary prediction and salary drivers** use rows with a usable `annual_salary_usd`. A positive median consistent with available bounds takes precedence over a valid range midpoint. Annual conversions use 2,080 hours, 260 days, 52 weeks, 26 biweekly periods, or 12 months. These are standardizing assumptions rather than observed work schedules. The export keeps annualized USD salaries from $10,000 through $1,000,000, inclusive. This filter is applied after annualization and conversion to USD.
- **Structured-only salary comparison** can start with location, work type, seniority, remote flag, and job industries. Keep the same structured predictors in the structured-plus-skills and optional structured-plus-text runs. Use IDs for joins and splits. Exclude listed currency, salary pay period, engagement outcomes, and company snapshots dated after the posting from predictors. If descriptions quote compensation, measure the effect of masking explicit compensation before interpreting score gains as evidence about job content.
- **Skill premiums** use job descriptions and mapped skills. Estimate premiums on jobs with usable salary. Fit skill vocabulary, pair selection, and TF-IDF on the training data when evaluating prediction.
- **Applicant interest and industry comparisons** use the available outcome for each question. Use applies, views, or the qualified apply rate as the outcome. For salary versus interest, require a usable salary and that specific outcome. Keep location, work type, seniority, industry, and promotion context for controls. Treat results as associations based on a snapshot.
- Use identical job IDs for all model comparisons. The draft work plan proposes an 80/20 split with a seed such as 42. Freeze the split once the group confirms the eligible sample and comparison protocol.

## Removed from the master

The output omits posting and application URLs, domains, company profile URLs, company street addresses and postal codes, company descriptions, secondary skill text, duplicate industry and skill codes, duplicate work-type storage, raw timestamps once converted or unused, expiry and closure fields, separate inferred-benefit arrays, raw salary min/median/max, the original listing timestamp, and the five salary audit fields for source, method, conflicts, outlier flags, and flagged amounts. The raw Kaggle bundle retains these fields for provenance.
