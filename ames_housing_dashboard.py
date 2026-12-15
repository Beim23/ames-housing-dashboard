# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "altair==6.4.0",
#     "marimo>=0.26.1",
#     "numpy==2.5.5",
#     "pandas==3.1.2",
#     "statsmodels==0.15.0",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    import altair as alt
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    return alt, mo, np, pd, sm, variance_inflation_factor


@app.cell
def _(mo):

    GROUP_NUMBER = "3"
    MEMBERS = [
        "Shreenath Shreepathi Hebbar",
        "Azmi Abubakar Badjuber",
        "Bayim Huseynzade",
    ]

    mo.md(
        f"""
        # Ames Housing Dashboard: Group {GROUP_NUMBER}

        **Contributing members:** {", ".join(MEMBERS)}
        """
    )


@app.cell
def _(pd):
    housing_url = "https://docs.google.com/spreadsheets/d/19DkHhRz3izIv7595Ff8WQZLSav1FAM7QhJU6mDp3tOA/export?format=csv"
    names_url = "https://docs.google.com/spreadsheets/d/1AlbjvPJSpqbmnKCVHFwGwx5CrxCGntVI7vPswiXp2W0/export?format=csv"

    house_raw = pd.read_csv(housing_url)

    # readable column names: original -> new
    column_names = pd.read_csv(names_url)
    house_raw = house_raw.rename(columns=dict(zip(column_names["original"], column_names["new"])))
    return (house_raw,)


@app.cell
def _(house_raw):
    house_clean = house_raw.copy()

    # 1a) NA means "feature is absent" (pandas reads the codes NA / None as NaN)
    absence_columns = [
        "alley", "masonry_type", "fireplace_quality", "pool_quality", "fence", "misc_feature",
        "basement_quality", "basement_condition", "basement_exposure",
        "basement_finish_type_1", "basement_finish_type_2",
        "garage_type", "garage_finish", "garage_quality", "garage_condition",
    ]
    house_clean[absence_columns] = house_clean[absence_columns].fillna("None")

    # 1b) genuinely missing values
    # lot_frontage: median of the same neighborhood (fallback: overall median)
    house_clean["lot_frontage"] = (
        house_clean["lot_frontage"]
        .fillna(house_clean.groupby("neighborhood")["lot_frontage"].transform("median"))
        .fillna(house_clean["lot_frontage"].median())
    )
    # masonry_area: the 8 missing houses also have no masonry type -> no veneer -> 0 sq ft
    house_clean["masonry_area"] = house_clean["masonry_area"].fillna(0)
    # electrical: 1 missing house -> most common system (SBrkr, 91%)
    house_clean["electrical"] = house_clean["electrical"].fillna(house_clean["electrical"].mode()[0])
    # garage_year_built: NaN only for houses without a garage -> use the house's build year
    house_clean["garage_year_built"] = house_clean["garage_year_built"].fillna(house_clean["year_built"])

    # 1c) total vs parts: keep the totals, drop their parts
    #   living_area   = first_floor_area + second_floor_area + low_quality_area
    #   basement_area = basement_finished_area_1 + basement_finished_area_2 + basement_unfinished_area
    parts_to_drop = [
        "first_floor_area", "second_floor_area", "low_quality_area",
        "basement_finished_area_1", "basement_finished_area_2", "basement_unfinished_area",
    ]
    house_clean = house_clean.drop(columns=parts_to_drop)

    # 1d) dwelling_class is a code, not a quantity (60 is not 3 x 20)
    house_clean["dwelling_class"] = house_clean["dwelling_class"].astype(str)
    None
    return (house_clean,)


@app.cell
def _(house_clean):
    # 2a) ordered levels -> numbers with .map()  (None / no feature = 0)
    quality_scale = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
    finish_scale = {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6}

    ordered_maps = {
        # Po < Fa < TA < Gd < Ex
        **{c: quality_scale for c in [
            "exterior_quality", "exterior_condition", "basement_quality", "basement_condition",
            "heating_quality", "kitchen_quality", "fireplace_quality",
            "garage_quality", "garage_condition", "pool_quality",
        ]},
        "basement_exposure": {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
        "basement_finish_type_1": finish_scale,
        "basement_finish_type_2": finish_scale,
        "garage_finish": {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3},
        "lot_shape": {"IR3": 1, "IR2": 2, "IR1": 3, "Reg": 4},
        "land_slope": {"Sev": 1, "Mod": 2, "Gtl": 3},
        "functional": {"Sal": 1, "Sev": 2, "Maj2": 3, "Maj1": 4, "Mod": 5, "Min2": 6, "Min1": 7, "Typ": 8},
        "paved_drive": {"N": 0, "P": 1, "Y": 2},
        "central_air": {"N": 0, "Y": 1},
    }

    house_ordered = house_clean.copy()
    for _col, _mapping in ordered_maps.items():
        house_ordered[_col] = house_ordered[_col].map(_mapping)

    # every mapped level must be known, otherwise .map() would silently create NaN
    unmapped_values = int(house_ordered[list(ordered_maps)].isna().sum().sum())
    None
    return (house_ordered,)


@app.cell
def _(house_ordered):
    # 2b) unordered text columns that make sense for an assessor
    candidate_columns = [
        "dwelling_class", "zoning", "land_contour", "lot_config", "neighborhood",
        "street", "alley", "utilities", "condition_1", "condition_2", "roof_material",
        "heating", "foundation", "masonry_type", "electrical", "garage_type",
        "fence", "misc_feature", "sale_condition",
    ]
    # share of the most common level per column
    dominant_share = (
        house_ordered[candidate_columns]
        .apply(lambda s: s.value_counts(normalize=True).iloc[0])
        .sort_values(ascending=False)
        .round(3)
    )
    # skip columns where (almost) every house has the same level
    SKIP_ABOVE = 0.95
    skipped_columns = dominant_share[dominant_share > SKIP_ABOVE].index.tolist()
    kept_columns = [c for c in candidate_columns if c not in skipped_columns]
    None
    # also left out on purpose: they duplicate information we already encode
    #  - building_type, house_style: overlap with dwelling_class (corr up to 1.00)
    #  - sale_type: overlaps with sale_condition (New vs Partial, corr 0.99)
    #  - roof_style (Gable/Hip are near-complements), exterior_1/2 (15+ levels, little value)
    #  - zoning, garage_type, masonry_type: removed after the VIF check below
    return dominant_share, kept_columns, skipped_columns


@app.cell
def _(dominant_share, mo, skipped_columns):
    mo.vstack([
        mo.md(f"Share of the most common level per unordered column. Skipped (> 95%): **{', '.join(skipped_columns)}**"),
        dominant_share.to_frame("most_common_share"),
    ])
    None


@app.cell
def _(house_ordered, kept_columns, pd):
    # 2c) text columns that are neither ordered nor kept are left out of the model
    left_out_columns = [
        c for c in house_ordered.columns
        if not pd.api.types.is_numeric_dtype(house_ordered[c]) and c not in kept_columns
    ]

    # one-hot encoding; the dropped (first alphabetical) level is the reference level
    house_encoded = pd.get_dummies(
        house_ordered.drop(columns=left_out_columns),
        columns=kept_columns,
        drop_first=True,
        dtype=int,
    )
    return (house_encoded,)


@app.cell
def _(house_encoded):
    y = house_encoded["sale_price"]
    # id is only a row label; sale_price is the target
    X_all = house_encoded.drop(columns=["id", "sale_price"])
    return X_all, y


@app.cell
def _(X_all, np, y):
    # 3a) highly correlated pairs (|r| > 0.8)
    _corr = X_all.corr().abs()
    _pairs = (
        _corr.where(np.triu(np.ones(_corr.shape), k=1).astype(bool))
        .stack()
        .rename("abs_correlation")
        .reset_index()
        .rename(columns={"level_0": "feature_a", "level_1": "feature_b"})
    )
    high_corr_pairs = (
        _pairs[_pairs["abs_correlation"] > 0.8]
        .sort_values("abs_correlation", ascending=False)
        .round(3)
        .reset_index(drop=True)
    )
    # strongest drivers of the price, for reference
    corr_with_price = X_all.corrwith(y).abs().sort_values(ascending=False).head(10).round(3)
    return corr_with_price, high_corr_pairs


@app.cell
def _(corr_with_price, high_corr_pairs, mo):
    mo.vstack([
        mo.md("**Feature pairs with |r| > 0.8**"),
        high_corr_pairs,
        mo.md("**Top 10 features by |r| with sale_price**"),
        corr_with_price.to_frame("abs_correlation"),
    ])
    None


@app.cell
def _(pd, sm, variance_inflation_factor):
    def vif_table(features):
        """VIF of every column (with an intercept in the model)."""
        _x = sm.add_constant(features.astype(float))
        return pd.Series(
            [variance_inflation_factor(_x.values, i) for i in range(1, _x.shape[1])],
            index=features.columns,
            name="VIF",
        ).sort_values(ascending=False).round(1)

    return (vif_table,)


@app.cell
def _(X_all, vif_table):
    vif_before = vif_table(X_all)
    return (vif_before,)


@app.cell
def _(mo, vif_before):
    mo.vstack([
        mo.md("**VIF before removing features (top 15; rule of thumb: > 10 is a problem)**"),
        vif_before.head(15).to_frame(),
    ])
    None


@app.cell
def _(X_all, vif_table):
    # 3b) remove redundant features (the one we keep is named in the reason)
    removal_reasons = {
        "garage_condition": "r = 0.96 with garage_quality, both almost constant (TA); keep neither, garage_finish and garage_cars cover it",
        "garage_quality": "see garage_condition",
        "garage_area": "r = 0.88 with garage_cars; keep garage_cars",
        "pool_quality": "r = 0.94 with pool_area; keep pool_area",
        "fireplace_quality": "r = 0.86 with fireplaces; keep fireplaces",
        "garage_year_built": "r = 0.85 with year_built (filled with year_built for no-garage houses)",
        "rooms": "r = 0.83 with living_area; keep living_area",
        "zoning_FV": "r = 0.86 with neighborhood_Somerst; neighborhood is more detailed",
        "zoning_RH": "zoning removed as a group (neighborhood covers it)",
        "zoning_RL": "zoning removed as a group (neighborhood covers it)",
        "zoning_RM": "zoning removed as a group (neighborhood covers it)",
        "zoning_C (all)": "zoning removed as a group (neighborhood covers it)",
    }
    _group_prefixes = ("garage_type_", "masonry_type_")  # VIF > 20 dummy groups; garage_cars / masonry_area cover them
    _to_drop = [c for c in X_all.columns if c in removal_reasons or c.startswith(_group_prefixes)]

    X_clean = X_all.drop(columns=_to_drop)
    removed_features = _to_drop
    vif_after = vif_table(X_clean)
    return X_clean, removed_features, vif_after


@app.cell
def _(X_clean, mo, removed_features, vif_after, y):
    mo.vstack([
        mo.md(
            f"Removed **{len(removed_features)}** redundant features. "
            f"**X_clean:** {X_clean.shape[0]} rows x {X_clean.shape[1]} columns, **y:** sale_price ({len(y)} values)."
        ),
        mo.md("**VIF after removal (top 15)**"),
        vif_after.head(15).to_frame(),
    ])
    None


@app.cell
def _(mo):
    mo.md("""
    ---
    ##Model Reduction: How Many Characteristics Do We Really Need?
    """)


@app.cell
def _(X_clean, np, pd, sm, y):
    ## written partially by AI
    current_cols = list(X_clean.columns)
    history = []
    step_features = {}

    gamma_family = sm.families.Gamma(link=sm.families.links.Log())

    while len(current_cols) >= 1:
        X_sub = sm.add_constant(X_clean[current_cols])
        m = sm.GLM(y, X_sub, family=gamma_family).fit()
        mae = np.mean(np.abs(m.resid_response))
        n = len(current_cols)

        step_features[n] = list(current_cols)

        pvals = m.pvalues.drop("const").fillna(1.0)
        worst_col = pvals.idxmax()
        worst_pval = pvals.max()

        history.append({
            "n_predictors": n,
            "aic": round(m.aic, 2),
            "mae": round(mae, 2),
            "next_dropped": worst_col if n > 1 else "None",
            "max_p_value": round(worst_pval, 4),
        })

        if n == 1:
            break
        current_cols.remove(worst_col)

    reduction_df = pd.DataFrame(history)
    reduction_df
    None
    return gamma_family, reduction_df, step_features


@app.cell
def _(alt, reduction_df):
    ### written partially by AI
    _chart_mae = (
        alt.Chart(reduction_df)
        .mark_line(point=True, color="#1f77b4")
        .encode(
            x=alt.X("n_predictors:Q", title="Number of Characteristics (Predictors)"),
            y=alt.Y("mae:Q", title="MAE ($ error)", scale=alt.Scale(zero=False)),
            tooltip=["n_predictors", "mae", "aic", "next_dropped"],
        )
        .properties(title="Trade-off: Characteristics vs. MAE ($)", width=350, height=260)
    )

    _chart_aic = (
        alt.Chart(reduction_df)
        .mark_line(point=True, color="#d62728")
        .encode(
            x=alt.X("n_predictors:Q", title="Number of Characteristics (Predictors)"),
            y=alt.Y("aic:Q", title="AIC (lower is better)", scale=alt.Scale(zero=False)),
            tooltip=["n_predictors", "aic", "mae", "next_dropped"],
        )
        .properties(title="Trade-off: Characteristics vs. AIC", width=350, height=260)
    )

    _chart_mae | _chart_aic


@app.cell
def _(X_clean, gamma_family, mo, np, pd, sm, step_features, y):
    ### written entirely by AI
    chosen_n = 15  
    X_final = X_clean[step_features[chosen_n]].copy()
    final_model = sm.GLM(y, sm.add_constant(X_final), family=gamma_family).fit()

    _coefs = final_model.params.drop("const")
    effects_df = pd.DataFrame({
        "characteristic": _coefs.index,
        "pct_change_per_1_unit": ((np.exp(_coefs) - 1) * 100).round(2),
        "pct_change_per_100_units": ((np.exp(_coefs * 100) - 1) * 100).round(2),
        "p_value": final_model.pvalues.drop("const").round(4),
    }).sort_values(by="pct_change_per_1_unit", key=abs, ascending=False)

    mo.vstack([
        mo.md(
            f"**Selected Final Model ({chosen_n} characteristics):** "
            f"AIC = **{final_model.aic:,.2f}** | "
            f"In-sample MAE = **${np.mean(np.abs(final_model.resid_response)):,.2f}**"
        ),
        effects_df,
    ])
    return X_final, chosen_n, final_model


@app.cell
def _(X_clean, chosen_n, mo):
    mo.md(f"""
    ### Verdict on Model Size (Question 1)
    * **Reduction Path:** Starting from **{X_clean.shape[1]}** cleaned characteristics, backward elimination removes non-significant predictors one by one down to **{chosen_n} key characteristics**.
    * **Where We Stopped & Why:** We stopped at **{chosen_n} characteristics** because every remaining predictor is statistically significant ($p < 0.05$) and sits right at the elbow of the error curve. Dropping further characteristics sharply increases valuation error, while keeping more than {chosen_n} forces inspectors to track dozens of extra fields for negligible accuracy gain.
    * **Optimism Caveat:** Because MAE is evaluated on the same 1,460 training sales, real-world error on unseen houses will be slightly higher.

    ---

    ##What Drives the Price, and By How Much? (Question 2)
    * **Quality & Condition Ratings:** Each **+1 point** increase on an ordered quality scale (e.g., `overall_quality` or `kitchen_quality`) multiplies expected value by the percentage shown in `pct_change_per_1_unit` (holding all else constant).
    * **Size & Area (`living_area`, `lot_area`, `basement_area`, `garage_cars`):** For square-footage features, each extra **100 sq ft** changes expected price by the percentage in `pct_change_per_100_units` (or per additional car space for `garage_cars`).
    * **Year Built / Remodeled:** Each newer construction or remodel year increases expected value by `pct_change_per_1_unit`%.
    * **Neighborhoods & Categories (Reference & Dropped Dummies):** Categorical indicators show the percentage premium or discount **compared to the alphabetical reference level** dropped during encoding. Any neighborhood or category dummy eliminated during reduction is **merged into that baseline reference group**, meaning those areas are valued at the baseline rate.
    """)


@app.cell
def _():
    return


@app.cell
def _(mo):
    mo.md("""
    ---

    ##Where Can We Not Trust the Model?
    """)


@app.cell
def _(alt, final_model, house_clean, mo, np, pd, y):
    ### partially by AI
    diagnostics_df = pd.DataFrame({
        "id": house_clean["id"],
        "neighborhood": house_clean["neighborhood"],
        "sale_condition": house_clean["sale_condition"],
        "actual_price": y,
        "predicted_price": final_model.fittedvalues,
        "dollar_error": final_model.fittedvalues - y,
        "abs_pct_error": (np.abs(final_model.fittedvalues - y) / y * 100).round(1),
        "deviance_resid": final_model.resid_deviance,
        "abs_deviance": np.abs(final_model.resid_deviance),
    })

    diagnostics_df["price_tier"] = pd.cut(
        diagnostics_df["actual_price"],
        bins=[0, 130000, 200000, 300000, np.inf],
        labels=[
            "Budget (<$130k)",
            "Mid-Range ($130k–$200k)",
            "Upper-Mid ($200k–$300k)",
            "Luxury (>$300k)",
        ],
    )

    by_condition = (
        diagnostics_df.groupby("sale_condition", observed=False)
        .agg(
            count=("id", "count"),
            mean_abs_deviance=("abs_deviance", "mean"),
            mean_abs_pct_error=("abs_pct_error", "mean"),
            median_dollar_error=("dollar_error", "median"),
        )
        .sort_values("mean_abs_deviance", ascending=False)
        .round(3)
        .reset_index()
    )

    by_tier = (
        diagnostics_df.groupby("price_tier", observed=False)
        .agg(
            count=("id", "count"),
            mean_abs_deviance=("abs_deviance", "mean"),
            mean_abs_pct_error=("abs_pct_error", "mean"),
            median_dollar_error=("dollar_error", "median"),
        )
        .round(3)
        .reset_index()
    )

    worst_houses = (
        diagnostics_df.sort_values("abs_deviance", ascending=False)
        .head(8)[
            [
                "id",
                "neighborhood",
                "sale_condition",
                "actual_price",
                "predicted_price",
                "abs_pct_error",
                "deviance_resid",
            ]
        ]
        .round({"predicted_price": 0, "deviance_resid": 3})
    )

    _chart_cond = (
        alt.Chart(by_condition)
        .mark_bar(color="#e45756")
        .encode(
            x=alt.X("mean_abs_deviance:Q", title="Mean |Deviance Residual|"),
            y=alt.Y("sale_condition:N", sort="-x", title="Sale Condition"),
            tooltip=["sale_condition", "count", "mean_abs_deviance", "mean_abs_pct_error"],
        )
        .properties(title="Model Error by Sale Condition", width=330, height=220)
    )

    _chart_tier = (
        alt.Chart(by_tier)
        .mark_bar(color="#f58518")
        .encode(
            x=alt.X("mean_abs_deviance:Q", title="Mean |Deviance Residual|"),
            y=alt.Y("price_tier:N", title="Actual Price Range"),
            tooltip=["price_tier", "count", "mean_abs_deviance", "mean_abs_pct_error"],
        )
        .properties(title="Model Error by Price Range", width=330, height=220)
    )

    mo.vstack([
            _chart_cond,
            _chart_tier,
            mo.md("**Top 8 Houses with the Largest Deviance Residuals (Worst Errors):**"),
            worst_houses,
        ])


    return (diagnostics_df,)


@app.cell
def _(X_final, diagnostics_df, final_model, gamma_family, mo, np, pd, sm, y):
    ##
    OUTLIER_THRESHOLD = 0.65
    outlier_mask = diagnostics_df["abs_deviance"] > OUTLIER_THRESHOLD
    n_outliers = int(outlier_mask.sum())

    X_no_outliers = X_final.loc[~outlier_mask]
    y_no_outliers = y.loc[~outlier_mask]

    model_no_outliers = sm.GLM(
        y_no_outliers, sm.add_constant(X_no_outliers), family=gamma_family
    ).fit()

    _mae_all = np.mean(np.abs(final_model.resid_response))
    _mae_clean_eval = np.mean(
        np.abs(final_model.predict(sm.add_constant(X_no_outliers)) - y_no_outliers)
    )
    _mae_refit = np.mean(np.abs(model_no_outliers.resid_response))

    _coef_shift = pd.DataFrame({
        "characteristic": X_final.columns,
        "pct_effect_all_1460": ((np.exp(final_model.params.drop("const")) - 1) * 100).round(2),
        "pct_effect_without_outliers": (
            (np.exp(model_no_outliers.params.drop("const")) - 1) * 100
        ).round(2),
    })
    _coef_shift["diff_pp"] = (
        _coef_shift["pct_effect_without_outliers"] - _coef_shift["pct_effect_all_1460"]
    ).round(2)

    outlier_summary_md = mo.md(f"""
    ### Handling Unusual Sales & Assessor Warnings

    * **Extreme Outliers Detected:** **{n_outliers} houses** have $|\\text{{deviance residual}}| > {OUTLIER_THRESHOLD}$ (mostly abnormal/distressed sales, family transfers, or ultra-large luxury homes sold at steep discounts).
    * **Impact of Removing Them:**
    * Overall MAE across all 1,460 houses: **${_mae_all:,.0f}**
    * MAE on the remaining {1460 - n_outliers} typical houses (original model): **USD {_mae_clean_eval:,.0f}** → refitted without outliers: **USD {_mae_refit:,.0f}**

    * *(Note: AIC is only valid when comparing models fitted on the exact same houses; refitting on the {1460 - n_outliers} typical houses yields AIC = **{model_no_outliers.aic:,.1f}**).*
    * **Our Decision:** We **keep all 1,460 houses** in the production model so inspectors see realistic error bounds, but **flag specific cases for manual appraisal**:
    1. **Non-normal sale conditions** (`Partial` new builds, `Abnorml` foreclosures/short sales, `Family` sales).
    2. **Extreme price tiers** (luxury homes above $300k and distressed properties below $130k).
    3. **Historical & Legal Caveat:** Data covers **Ames only from 2006–2010** (spanning the 2008 housing crisis). Moreover, **market sale price is not identical to statutory assessed value**, which follows local tax assessment rules and base years.
    """)

    mo.vstack([
        outlier_summary_md,
        mo.md("**Coefficient Stability Check (All Houses vs. Outliers Removed):**"),
        _coef_shift.sort_values(by="diff_pp", key=abs, ascending=False).head(8),
    ])


@app.cell
def _(mo):
    mo.md(f"""
    ---

    ##Assessor Valuation Tool
    """)


@app.cell
def _(X_final, mo, pd):
    ### written entirely by AI
    valuation_inputs = {}

    for _col in X_final.columns:
        _series = X_final[_col]
        _unique_vals = sorted(_series.unique())
        _label = _col.replace("_", " ").title()

        if set(_unique_vals).issubset({0, 1}) and len(_unique_vals) <= 2:
            valuation_inputs[_col] = mo.ui.checkbox(
                value=bool(int(_series.median())),
                label=f"{_label} (Yes / No)",
            )
        elif pd.api.types.is_integer_dtype(_series) and len(_unique_vals) <= 15:
            valuation_inputs[_col] = mo.ui.slider(
                start=int(_series.min()),
                stop=int(_series.max()),
                step=1,
                value=int(_series.median()),
                label=_label,
                show_value=True,
            )
        else:
            _is_int = pd.api.types.is_integer_dtype(_series)
            valuation_inputs[_col] = mo.ui.number(
                start=float(_series.min()),
                stop=float(_series.max()),
                step=1.0 if _is_int else 10.0,
                value=int(_series.median()) if _is_int else round(float(_series.median()), 1),
                label=_label,
            )

    valuation_form = mo.ui.dictionary(valuation_inputs)

    _items = list(valuation_form.values())
    _mid = (len(_items) + 1) // 2
    mo.hstack([mo.vstack(_items[:_mid]), mo.vstack(_items[_mid:])], justify="start", gap=2)
    return (valuation_form,)


@app.cell
def _(X_final, chosen_n, final_model, mo, np, pd, sm, valuation_form):
    ##partly ai
    _input_vals = {
        col: int(val) if isinstance(val, bool) else val
        for col, val in valuation_form.value.items()
    }
    new_house = pd.DataFrame([_input_vals], columns=X_final.columns)
    new_house_with_const = sm.add_constant(new_house, has_constant="add")

    predicted_val = float(final_model.predict(new_house_with_const).iloc[0])
    _model_mae = float(np.mean(np.abs(final_model.resid_response)))
    _low_est = max(0.0, predicted_val - _model_mae)
    _high_est = predicted_val + _model_mae

    mo.callout(
        mo.md(
            f"### Estimated Sale Value: **${predicted_val:,.0f}**\n"
            f"Typical ±1 MAE range: **${_low_est:,.0f} – ${_high_est:,.0f}** "
            f"*(based on {chosen_n}-characteristic Gamma GLM; verify manually if sale condition is abnormal or price exceeds $300k)*."
        ),
        kind="success",
    )


if __name__ == "__main__":
    app.run()
