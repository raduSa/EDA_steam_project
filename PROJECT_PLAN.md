# Steam Game Success Dataset: Project Plan

## 1. Goal

Build an **original tabular dataset** of Steam games from the public Steam APIs and store pages. Then compare a few classic models on it:

- linear / logistic regression (with regularisation) as the baseline
- tree-based models: random forest and gradient boosting (e.g. LightGBM / XGBoost)

Each game is **one row**. This is a cross-sectional dataset, not a time series. The features describe what was known about a game **at or before its release**. The targets describe how the game did in a **fixed window after release**.

---

## 2. Targets

All targets use a fixed horizon of **H = 12 months after release** (this can be changed, but it must be the same for every game). The horizon makes old and new games comparable: without it, a game released 6 years ago has had 6 years to collect reviews.

### T1: Review volume (regression), the main target

```
y1 = log1p( number of reviews in the first H months after release )
```

- This is the proxy for commercial success / sales (see Section 6).
- The log transform is needed because the distribution is extremely heavy-tailed: most games have fewer than 50 reviews, while a few have hundreds of thousands.
- Expected difficulty: easy to medium. Store metadata and developer track record explain a good share of the variance.

### T2: Review sentiment (regression), the hard target

```
y2 = positive_reviews_H / (positive_reviews_H + negative_reviews_H)      (in [0, 1])
```

- Only defined for games with **at least N_min reviews** in the window (suggested N_min = 50). Below that the ratio is mostly noise (3 positive out of 4 is "75%").
- Optionally, weight rows by review count during training and evaluation.
- Expected difficulty: hard. Quality is poorly visible in metadata. A low R² is an expected, reportable result, not a failure.

### T3: Steam review label (multiclass classification)

Steam's store label combines the **share of positive reviews** with a **minimum review count**. Commonly documented thresholds (verify against the store before finalising):

| Label | % positive | Review count |
|---|---|---|
| Overwhelmingly Positive | 95–100 % | ≥ 500 |
| Very Positive | 80–100 % | ≥ 50 (unless it qualifies for Overwhelmingly) |
| Positive | 80–100 % | 10–49 |
| Mostly Positive | 70–79 % | ≥ 10 |
| Mixed | 40–69 % | ≥ 10 |
| Mostly Negative | 20–39 % | ≥ 10 |
| Negative | 0–19 % | 10–49 |
| Very Negative | 0–19 % | 50–499 |
| Overwhelmingly Negative | 0–19 % | ≥ 500 |
| *(no label)* | — | < 10 |

The label is computed from the **H-month counts** using the rule above, so it is consistent with T1 and T2. It is not the game's current label.

Rare classes (the negative labels and Overwhelmingly Positive) can be merged into coarser groups if needed, e.g. `Negative-ish / Mixed / Mostly Positive / Positive / Very Positive+`.

The **experiment** compares two approaches:

1. **Direct:** train a classifier on the label.
2. **Composed:** predict T1 and T2 with regressors, then apply the threshold rule.

Errors in T2 are expected to dominate the composed approach. How it compares to the direct approach is the interesting finding.

---

## 3. Data sources

| # | Source | Endpoint | Key | Used for |
|---|---|---|---|---|
| A | Steam Web API: app list | `https://api.steampowered.com/IStoreService/GetAppList/v1/?key=KEY&include_games=true&max_results=50000&last_appid=…` | yes (free) | list of all app IDs |
| B | Store API: app details | `https://store.steampowered.com/api/appdetails?appids=ID&cc=us&l=english` | no | most features |
| C | Store API: review summary | `https://store.steampowered.com/appreviews/ID?json=1&language=all&purchase_type=steam&filter=all&num_per_page=0` | no | lifetime review totals (filtering, sanity check) |
| D | Store: review histogram | `https://store.steampowered.com/appreviewhistogram/ID?l=english&review_score_preference=0` | no | **monthly positive/negative counts → targets** |
| E | Store page (scrape) | `https://store.steampowered.com/app/ID/` | no | user tags with vote counts, curator count, extra flags |
| F | SteamSpy (optional) | `https://steamspy.com/api.php?request=appdetails&appid=ID` | no | owner range (comparison only, never a feature) |

Notes:
- **B, C, D are unofficial endpoints.** They are widely used, but undocumented and may change.
- **D must be verified first.** Check on ~20 games that the `rollups` cover the whole lifetime, what granularity they use (week vs month), and whether the totals roughly match C. If D is unusable, fall back to paging through individual reviews from C (`num_per_page=100`, `cursor=…`, read `timestamp_created`) up to the end of the window. This works but is expensive for very popular games, so cap the number of pages and mark those games as "≥ cap".
- `appdetails` accepts only **one app ID per call** for full data.
- Commonly reported rate limit for B: about **200 requests per 5 minutes per IP**. Plan for ~1.5 s between requests, plus exponential backoff on HTTP 429 / empty responses.
- SteamSpy asks for at most 1 request per second.

---

## 4. Step-by-step data collection

General rules for every step:
- **Cache every raw response to disk** (`data/raw/<source>/<appid>.json|html`) before parsing. The scraper must be resumable and never re-download what it already has.
- Log failures (HTTP status, empty `success: false`) to a file for later retries.
- Be polite: fixed delay, backoff, an honest User-Agent, and no parallel hammering. Collect no personal data (no reviewer IDs or profiles).
- Record the **snapshot date** of the collection; it is needed for the censoring filter.

### Step 0: Setup
- Get a free Steam Web API key (needed for A only).
- Python stack: `requests`, `beautifulsoup4` / `lxml`, `pandas`, `tqdm`; `pyarrow` for parquet output.
- Structure: `src/collect/` (one script per source), `src/build/` (parsing + features), `data/raw/`, `data/interim/`, `data/processed/`.

### Step 1: App list (source A)
- Page through `GetAppList` with `last_appid` until `have_more_results` is false.
- Save `appid, name, last_modified`. This is ~100k+ entries, still including some non-games.

### Step 2: App details (source B)
- For each app ID, fetch `appdetails`. Keep the raw JSON.
- Filter immediately:
  - `type == "game"` (drop DLC, demos, soundtracks, tools, videos)
  - `release_date.coming_soon == false`
  - release date parseable
- Release date for the filter: `released ≤ snapshot_date − H − 1 month` (the margin covers delayed reviews and late histogram updates).
- Optional lower bound to keep the market comparable, e.g. released ≥ 2015-01-01.
- Apply **only the hard filters** from Section 5.1 at this point. Do **not** apply the indie scope filter (major publishers, price cap) during collection. Big publishers' games are still collected, because they are needed for the publisher track-record features (Section 5.3) and for the full-population ablation. The indie filter is applied when building the final dataset.
- For track-record features, older games (before the study window) are useful too. Keep them in the catalogue, flagged `in_study_window = false`.
- At ~1.5 s per call this is the slowest step: roughly 40 hours for 100k apps. Run it in the background and resume it on restart. To shrink it, get candidate games from SteamSpy's `request=all` pages first and query only those.

### Step 3: Review summary (source C)
- For the surviving games, fetch `query_summary` (one call each, `num_per_page=0`).
- Drop games with `total_reviews < 10`. They can never get a label, and they make up a large share of Steam (*state this filter explicitly in the report as a population definition*).

### Step 4: Review histogram → targets (source D)
- Fetch the histogram for each remaining game.
- Sum `recommendations_up` / `recommendations_down` over the rollups whose date falls in `[release_date, release_date + H)`.
- Store `pos_H`, `neg_H`, `n_H = pos_H + neg_H`, and the granularity used.
- Caveat to verify and document: whether the histogram counts the same review population (purchase type, language, off-topic periods excluded) as the store label. Small differences from the store label are acceptable if documented.

### Step 5: Store page scrape (source E)
- Request with age-gate cookies: `birthtime=0`, `lastagecheckage=1-0-1900`, `wants_mature_content=1`, plus `Steam_Language=english`.
- Extract:
  - **User tags with vote counts.** Get them from the embedded `InitAppTagModal(…, [ {tagid, name, count, …} ])` JSON if present, otherwise from `a.app_tag` elements (which give rank order only).
  - Number of curator reviews ("N Curators have reviewed this product").
  - Steam Deck compatibility, if present in the page data. It can also come from `https://store.steampowered.com/saleaction/ajaxgetdeckappcompatibilityreport?nAppID=ID` (unofficial; verify).
  - Anything not already in B: e.g. franchise/series link, "Includes N Steam achievements" (cross-check with B).
- Selectors will break eventually. Keep the HTML cached so pages can be re-parsed without re-downloading.

### Step 6: SteamSpy (optional, source F)
- `owners` range only, used for the sales-proxy comparison in Section 6. **Never use it as a feature** (it is itself an estimate built mostly from review data).

### Step 7: Assemble
- Parse the raw caches into one table keyed by `appid`. Save it to `data/interim/games_raw.parquet`.
- Then run preprocessing (Section 5) and save `data/processed/dataset.parquet` plus a **data dictionary** (column, type, source, description).

---

## 5. Preprocessing

### 5.1 Population: which games to keep

The target population is **mostly indie / small-publisher games on PC**. Games from big publishers are driven by marketing budgets, established franchises and pre-existing audiences, none of which is visible in the store data. Their review counts are orders of magnitude larger, so they dominate the error metrics and skew the models.

**Golden rule: filter only on information known at release, never on the outcome.** For example, "drop games with more than 50k reviews" would cut off the top of the target distribution and bias every model. Filters based on publisher identity, price or genre are fine.

#### Hard filters (always applied)

| Filter | Reason |
|---|---|
| `type == "game"` | removes DLC, demos, soundtracks, videos, tools |
| released (`coming_soon == false`), parseable release date | no target otherwise |
| whole H-month window observed: `release_date + H + 1 month ≤ snapshot_date` | **right-censoring**: a game released 4 months ago has an incomplete window and must be dropped, not kept with a smaller count |
| release date within the study window (e.g. ≥ 2015-01-01) | keeps the market comparable; very old games have different review behaviour and a different sales-per-review ratio |
| lifetime `total_reviews ≥ 10` | can never get a Steam label; this is the population definition. It also removes most shovelware and asset flips. |
| `appdetails` returns `success: true` with `cc=us` | region-locked / delisted pages cannot be parsed consistently |
| **not** free-to-play (`is_free == false`) | F2P games have a very different review-to-player ratio and monetisation; the sales interpretation (Section 6) does not apply. Optionally keep them as a separate subset. |
| genres not purely software (`Utilities`, `Design & Illustration`, `Video Production`, `Audio Production`, `Animation & Modeling`, `Software Training`, `Web Publishing`, `Education`, `Photo Editing`, `Accounting`) | non-games occasionally carry `type == "game"` |
| no duplicates / re-releases (remasters, "Definitive Edition", "GOTY" as separate apps) | they inherit the audience of the original; drop them, or keep only the first release |

#### Indie scope filter (main dataset)

A game is **kept** in the main (indie) dataset if **all** of the following hold:

1. **Not published by a major publisher.** Use a fixed, hand-maintained list, matched case-insensitively on `publishers` (including obvious sub-labels). It should include at least: Electronic Arts, Ubisoft, Activision (Blizzard), Bethesda Softworks, Xbox Game Studios / Microsoft, Sony Interactive Entertainment / PlayStation Publishing, Square Enix, SEGA, Bandai Namco Entertainment, Capcom, KONAMI, Warner Bros. Games, 2K / Take-Two / Rockstar Games, Embracer / Plaion / THQ Nordic, Focus Entertainment, Koei Tecmo, Nexon, NetEase, Tencent, Krafton. Save the list in the repository (`config/major_publishers.txt`) so the filter is reproducible.
2. **Launch price ≤ $30** (`price_overview.initial`). Full-price AAA ($50–70) is almost never indie.
3. **Not part of a known big franchise.** This is implied by rule 1 in most cases. Optionally flag titles whose name contains a franchise of a major publisher.

Supporting signal (a feature, **not** a filter): whether the developer self-declared the `Indie` genre on Steam. It is too permissive to filter on (many mid-size games use it) and too strict (some small games omit it). It is still a useful feature and makes a good sanity check: report the share of kept games that carry it.

**Mid-size indie publishers** (e.g. Devolver Digital, Annapurna Interactive, Raw Fury, tinyBuild, Team17, Paradox, Chucklefish, Humble Games) are **kept**. Their effect is captured by the publisher track-record features (Section 5.3) instead of being filtered out. This is the compromise between "drop big names" and "let the model learn publisher strength".

#### Alternative / ablation: keep everything, let features handle it

As a comparison, also train on the **full** population (hard filters only), adding:
- `is_major_publisher` (the flag from the list above)
- the publisher track-record aggregates from Section 5.3

Then report:
- performance on the indie subset vs. the full set
- how much the publisher features matter (feature importance; with/without ablation)

This shows whether filtering or feature engineering handles publisher size better, which is a useful finding for the report.

#### Target-specific subsets
- T1: all kept games.
- T2: kept games with `n_H ≥ N_min` (50).
- T3: kept games with `n_H ≥ 10`.

#### Biases to document
- **Survivorship:** delisted games are missing from the app list.
- **Population cut:** games with fewer than 10 reviews are excluded, so the models describe games that got *some* traction.
- **Indie definition:** it is rule-based. List the rules and the number of games each rule removes (a filtering funnel table / chart in the report).

### 5.2 Leakage: which fields must NOT be features

Rule: a feature is allowed only if it was (approximately) known **at release time**.

| Field | Problem | Action |
|---|---|---|
| `recommendations.total` (appdetails) | it *is* the review count | **drop** |
| lifetime review totals / current label (C) | target information | drop (filtering only) |
| SteamSpy owners, playtime, CCU | post-release outcomes | drop |
| current concurrent players | post-release outcome | drop |
| DLC count / DLC list | mostly released after the game, and more DLC follows success | drop, or replace with "DLC available at launch" if derivable |
| `price_overview.final` / `discount_percent` | depends on a current sale | use `price_overview.initial` only |
| current price in general | may have changed since launch | accept as an approximation; document it |
| user tags & vote counts | community-voted, accumulate after release; vote counts scale with popularity | use **tag presence / rank** (top-K), **not raw vote counts**; document as a limitation |
| curator count | grows with popularity after release | drop, or treat as a deliberately "leaky" ablation feature |
| Metacritic score | usually published around launch; mostly missing | allowed, with a missing-indicator |
| achievements count, screenshots, description | can be updated post-release | accept as an approximation |
| Early Access flag (current) | the release date may be the EA start; leaving EA is an outcome | use "launched in Early Access" if derivable, otherwise document it |

### 5.3 Developer / publisher track-record features (most useful, most leak-prone)

For each game *g* released at time *t*:
- Use only games by the same developer/publisher whose **H-month window ended before *t***, i.e. `release_date_prior + H ≤ t`. Otherwise the feature contains outcomes that were not yet known at *t*.
- Compute the aggregates **separately for the developer and for the publisher** (if they differ):

  | Feature | Developer | Publisher |
  |---|---|---|
  | number of prior qualifying releases | `dev_n_prior` | `pub_n_prior` |
  | median prior `log1p(n_H)` | `dev_med_log_reviews` | `pub_med_log_reviews` |
  | max prior `log1p(n_H)` (best hit so far) | `dev_max_log_reviews` | `pub_max_log_reviews` |
  | review-weighted mean prior positive ratio | `dev_mean_pos_ratio` | `pub_mean_pos_ratio` |
  | `log1p(n_H)` of the most recent prior release | `dev_last_log_reviews` | `pub_last_log_reviews` |
  | years since first release on Steam | `dev_years_active` | `pub_years_active` |
  | releases in the past 12 months (output rate) | `dev_recent_releases` | `pub_recent_releases` |

- Plus: `is_self_published` (developer == publisher) and `is_major_publisher` (from the list in Section 5.1).
- Games with no qualifying prior game get 0 / NaN plus `dev_is_debut` / `pub_is_debut` flags. Debut games are the majority of indie titles, so the model must cope with these features being missing.
- Shrink the aggregates for entities with few prior releases (e.g. blend the median with the global training median, weighted by `n_prior / (n_prior + m)` with `m ≈ 3`). One lucky hit should not make a publisher look "major".
- Compute these from the **full** collected catalogue, including games outside the train window and games removed by the indie filter (a big publisher's prior games still describe it), but always under the time rule above.
- Prior games with fewer than 10 reviews are dropped from the dataset (Step 3) but still count as releases. Compute `*_n_prior` and `*_recent_releases` from the full `appdetails` catalogue. For review-based aggregates, use their lifetime totals from source C as an approximation of `n_H`, or treat them as `n_H ≈ 0`. Otherwise prolific developers of failed games look better than they are.
- Normalise publisher/developer names before grouping: case, punctuation, suffixes like "Ltd.", "Inc.", "LLC", "Games", "Studio". Multiple publishers per game: use the first listed, or aggregate with max.

### 5.4 Feature engineering
- **Multi-label fields** (genres, categories, tags): multi-hot encoding. For tags, keep the top-K most frequent tags (e.g. K = 50–100) and optionally weight them by rank (top-3 tags weigh more).
- **Languages:** parse the `supported_languages` HTML string into `n_languages`, `n_full_audio` (the `*` marker), and `has_english`.
- **Price:** `price_usd` (from `initial`, in cents → dollars), `is_free`, and `log1p(price)`.
- **Dates:** release year, month, day of week, and "released during a major sale / festival window" (optional flag).
- **Text-derived (simple, non-NLP):** length of the short and detailed descriptions, number of screenshots and movies.
- **Platforms:** windows / mac / linux flags. Also `required_age`, controller support, and the presence of Metacritic, achievements, workshop, cloud saves, multiplayer modes (from categories).
- **Missing values:** explicit indicator columns. Tree models can use NaN directly; linear models need imputation.

### 5.5 Train / validation / test split
- **Split by release date, not randomly.** This mimics "predict how a new game will do" and stops future information leaking through shared developers and trends. Example (adjust to the snapshot date):
  - train: released 2015 – 2022
  - validation: 2023
  - test: 2024 – end of the censoring cutoff
- A random split can be reported as well, for comparison. It is usually more optimistic.
- Fit **everything** (imputers, scalers, top-K tag vocabulary, any target encoding) on the training set only.
- Deduplicate by `appid`. Also consider grouping re-releases / remasters of the same game.

---

## 6. Link to sales: the Boxleiter method

Steam does not publish sales. The industry-standard way to estimate them is the **review-to-sales ratio** (often called the "Boxleiter method"):

```
estimated_sales ≈ k × number_of_reviews
```

- *k* is commonly cited at roughly **30–60** for recent games, with an often quoted midpoint around 50. It has historically been higher for older games, and it varies by price, genre, audience and region. Free-to-play games have a much higher (and much less stable) ratio and should be treated separately or excluded from sales estimates.
- Because T1 is in log space:

  ```
  log(sales_H) ≈ log(k) + log(reviews_H)
  ```

  So **a model of log(reviews) is a model of log(sales) up to an additive constant**. All error metrics on T1 (RMSE in log units, R²) carry over to log-sales unchanged. The uncertainty in *k* adds a multiplicative band on top: with *k* ∈ [30, 60], any sales estimate is only known within a factor of about 2.
- **Reporting:** convert predictions into a sales range `[k_low·ŷ, k_high·ŷ]` rather than a single number.
- **Gross revenue (rough):**

  ```
  revenue_gross ≈ sales × launch_price × d
  ```

  where *d* ≈ 0.5–0.8 accounts for discounts and regional pricing. Steam's revenue share (30%, lower above high revenue thresholds) is deducted afterwards for net developer revenue. Price is also a feature, so a revenue target is partly circular. Present it as an interpretation of T1, not as a separate modelling target.
- **Optional sanity check:** compare `k × n_lifetime` with the SteamSpy owner range (Step 6) and report how often it falls inside the range. Keep in mind that both are estimates, and neither is ground truth.

**Conclusion for the report:** review count is the best publicly observable proxy for sales. Modelling sales directly would give either the same signal (a linear transform in log space) or a noisier version of it (SteamSpy ranges, revenue estimates).

---

## 7. Modelling (brief)

- **Baselines:** predict the training mean (regression) / majority class (classification).
- **Linear models:** ridge / lasso regression for T1 and T2; multinomial logistic regression for T3.
- **Tree models:** random forest; gradient boosting (LightGBM / XGBoost).
- **Metrics:**
  - T1 / T2: MAE, RMSE (in log units for T1), R².
  - T3: macro-F1, balanced accuracy, confusion matrix. Since the classes are ordered, also report the share of predictions within ±1 class.
- **Interpretation:** feature importances / SHAP for the tree models, coefficients for the linear models.

---

## 8. Risks and open questions

- The unofficial endpoints (B, C, D, E) may change or rate-limit harder. Mitigation: caching, resumability, and verifying D early.
- Histogram granularity: if rollups are weekly for recent games and monthly for older ones, the H-month window can only be aligned approximately.
- Tags and some metadata are observed today, not at launch. This is an acknowledged approximation.
- Steam's exact label thresholds and review-population rules should be confirmed against the live store for a sample of games.
- Scraping must stay within reasonable use (low request rate, academic purpose, no personal data). Check Steam's terms before publishing the raw dataset; publishing derived features is safer.
