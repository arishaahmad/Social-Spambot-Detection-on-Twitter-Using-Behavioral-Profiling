"""
Apriori association rule mining for behavioral profiling (RQ4 / H4).

Pipeline:
  1. Encode discretized features + the class label as transactions.
  2. Run Apriori to find frequent itemsets at min_support.
  3. Generate rules at min_confidence.
  4. Filter to rules whose consequent is exactly one class item and whose
     antecedent contains no class item.
  5. Sort by confidence within each class and render the top rules in
     plain English for the report.

If the global support threshold is too strict for an under-represented class
(typically TRD), `mine_rules_per_class` runs Apriori once per class on its
subset of the training data so rare-class rules still surface.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

from . import (
    APRIORI_MIN_CONFIDENCE,
    APRIORI_MIN_SUPPORT,
    ARM_DIR,
    CLASS_LABELS,
)


# ---------------------------------------------------------------------------
# Verbalization tables — used by rule_to_english
# ---------------------------------------------------------------------------

_FEATURE_TO_NOUN = {
    "followers_count": "followers",
    "friends_count": "friends",
    "statuses_count": "tweets",
    "favourites_count": "favourites",
    "listed_count": "list memberships",
    "account_age_days": "account age",
    "follower_friend_ratio": "follower/friend ratio",
    "statuses_per_day": "tweets per day",
}

_BINARY_PHRASES = {
    ("verified", "0"): "is not verified",
    ("verified", "1"): "is verified",
    ("has_profile_image", "0"): "has no profile image",
    ("has_profile_image", "1"): "has a profile image",
    ("has_description", "0"): "has no description",
    ("has_description", "1"): "has a description",
    ("has_url", "0"): "has no URL",
    ("has_url", "1"): "has a URL",
}

_CLASS_VERB_PHRASE = {
    "GEN": "is genuine",
    "SOC": "is a social spambot",
    "TRD": "is a traditional spambot",
    "FAK": "is a fake follower",
}


# ---------------------------------------------------------------------------
# Transaction building
# ---------------------------------------------------------------------------

def to_transactions(X_discrete: pd.DataFrame, y: pd.Series) -> list[list[str]]:
    """Each row becomes a transaction: feature-bin items + the class item.

    The discretized frame already carries items as strings like
    'followers_count_low' or 'verified_1'; we only have to append the class.
    """
    transactions: list[list[str]] = []
    for (_, row), label in zip(X_discrete.iterrows(), y, strict=True):
        transactions.append(list(row.values) + [f"class_{label}"])
    return transactions


def _encode(transactions: list[list[str]]) -> pd.DataFrame:
    encoder = TransactionEncoder()
    matrix = encoder.fit_transform(transactions)
    return pd.DataFrame(matrix, columns=encoder.columns_)


# ---------------------------------------------------------------------------
# Rule mining
# ---------------------------------------------------------------------------

def _is_class_item(item: str) -> bool:
    return item.startswith("class_")


def _filter_class_rules(rules: pd.DataFrame) -> pd.DataFrame:
    """Keep rules whose consequent is exactly one class item and whose
    antecedent contains no class items."""
    if rules.empty:
        return rules

    def _ok_consequent(c: frozenset) -> bool:
        return len(c) == 1 and _is_class_item(next(iter(c)))

    def _ok_antecedent(a: frozenset) -> bool:
        return not any(_is_class_item(item) for item in a)

    keep = rules["consequents"].apply(_ok_consequent) & rules["antecedents"].apply(_ok_antecedent)
    out = rules.loc[keep].copy()
    out["class_label"] = out["consequents"].apply(
        lambda c: next(iter(c)).removeprefix("class_")
    )
    return out


def mine_rules(
    X_discrete: pd.DataFrame,
    y: pd.Series,
    min_support: float = APRIORI_MIN_SUPPORT,
    min_confidence: float = APRIORI_MIN_CONFIDENCE,
) -> pd.DataFrame:
    """Run Apriori on the joint feature+class itemset space.

    Returns a frame with columns:
      class_label, antecedents, consequents, support, confidence, lift,
      antecedent_str, consequent_str, rule_english.
    """
    transactions = to_transactions(X_discrete, y)
    encoded = _encode(transactions)

    frequent = apriori(encoded, min_support=min_support, use_colnames=True)
    if frequent.empty:
        return pd.DataFrame(
            columns=[
                "class_label", "antecedents", "consequents",
                "support", "confidence", "lift",
                "antecedent_str", "consequent_str", "rule_english",
            ]
        )

    rules = association_rules(
        frequent,
        metric="confidence",
        min_threshold=min_confidence,
    )
    rules = _filter_class_rules(rules)
    if rules.empty:
        return rules

    rules["antecedent_str"] = rules["antecedents"].apply(_format_set)
    rules["consequent_str"] = rules["consequents"].apply(_format_set)
    rules["rule_english"] = rules.apply(
        lambda r: rule_to_english(r["antecedents"], r["consequents"]), axis=1
    )
    return rules.sort_values(
        ["class_label", "confidence", "support"], ascending=[True, False, False]
    ).reset_index(drop=True)


def _antecedent_matches(X_discrete: pd.DataFrame, antecedent: frozenset) -> pd.Series:
    """Vectorized row-match for an antecedent itemset.

    Each item is a string like 'followers_count_low' or 'verified_1'.
    We split on the last underscore to get the column name, then check
    equality — no row-by-row Python iteration needed.
    """
    mask = pd.Series(True, index=X_discrete.index)
    for item in antecedent:
        feature, bin_label = _split_item(item)
        if feature not in X_discrete.columns:
            return pd.Series(False, index=X_discrete.index)
        mask = mask & (X_discrete[feature] == item)
    return mask


def mine_rules_per_class(
    X_discrete: pd.DataFrame,
    y: pd.Series,
    min_support: float = APRIORI_MIN_SUPPORT,
    min_confidence: float = APRIORI_MIN_CONFIDENCE,
) -> pd.DataFrame:
    """Run Apriori once per class on the within-class subset, then attach the
    class as the consequent. This is the fallback when the global support
    threshold leaves an under-represented class without rules."""
    frames: list[pd.DataFrame] = []
    for label in CLASS_LABELS:
        mask = (y == label).values
        if not mask.any():
            continue
        X_cls = X_discrete.loc[mask]
        # Build transactions without the class item — we'll add it manually.
        transactions = [list(row.values) for _, row in X_cls.iterrows()]
        encoded = _encode(transactions)
        frequent = apriori(encoded, min_support=min_support, use_colnames=True)
        if frequent.empty:
            continue
        rules = association_rules(
            frequent,
            metric="confidence",
            min_threshold=min_confidence,
        )
        if rules.empty:
            continue
        # In per-class mining the support is class-conditional. To keep
        # comparability with the global pipeline we recompute confidence as
        # P(class | antecedent) using the full dataset — i.e., the fraction
        # of accounts matching the antecedent that also have this class.
        n_total = len(X_discrete)
        for _, rule in rules.iterrows():
            ant_matches = _antecedent_matches(X_discrete, rule["antecedents"])
            ant_count = int(ant_matches.sum())
            if ant_count == 0:
                continue
            both_count = int((ant_matches & mask).sum())
            confidence = both_count / ant_count
            if confidence < min_confidence:
                continue
            support = both_count / n_total
            class_support = mask.sum() / n_total
            lift = confidence / class_support if class_support > 0 else np.nan
            ants = rule["antecedents"]
            cons = frozenset({f"class_{label}"})
            frames.append(
                pd.DataFrame(
                    [{
                        "class_label": label,
                        "antecedents": ants,
                        "consequents": cons,
                        "support": support,
                        "confidence": confidence,
                        "lift": lift,
                        "antecedent_str": _format_set(ants),
                        "consequent_str": _format_set(cons),
                        "rule_english": rule_to_english(ants, cons),
                    }]
                )
            )
    if not frames:
        return pd.DataFrame(
            columns=[
                "class_label", "antecedents", "consequents",
                "support", "confidence", "lift",
                "antecedent_str", "consequent_str", "rule_english",
            ]
        )
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["class_label", "confidence", "support"], ascending=[True, False, False])
        .reset_index(drop=True)
    )


def top_n_per_class(rules: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Top-N rules per class by confidence, then support."""
    if rules.empty:
        return rules
    parts = []
    for label, group in rules.groupby("class_label", sort=False):
        parts.append(group.nlargest(n, ["confidence", "support"]))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def _split_item(item: str) -> tuple[str, str]:
    """Split an item like 'followers_count_low' into ('followers_count', 'low').

    Items follow `<feature_name>_<bin_label>` where the feature name itself
    can contain underscores; the bin label is always the final token.
    """
    feature, _, bin_label = item.rpartition("_")
    return feature, bin_label


def _verbalize_item(item: str) -> str:
    feature, bin_label = _split_item(item)
    if (feature, bin_label) in _BINARY_PHRASES:
        return _BINARY_PHRASES[(feature, bin_label)]
    if feature in _FEATURE_TO_NOUN:
        article = "an" if bin_label[0] in "aeiou" else "a"
        return f"has {article} {bin_label} {_FEATURE_TO_NOUN[feature]}"
    return item  # safety fallback — keep raw string if unknown


def _format_set(items: frozenset) -> str:
    """Tidy bracketed list for tables: '{followers_count_low, has_url_0}'."""
    return "{" + ", ".join(sorted(items)) + "}"


def rule_to_english(antecedent: frozenset, consequent: frozenset) -> str:
    """Render a single rule as a sentence."""
    parts = [_verbalize_item(item) for item in sorted(antecedent)]
    if not parts:
        antecedent_phrase = "any account"
    elif len(parts) == 1:
        antecedent_phrase = f"an account {parts[0]}"
    else:
        antecedent_phrase = "an account " + ", ".join(parts[:-1]) + ", and " + parts[-1]

    cons_item = next(iter(consequent))
    cls = cons_item.removeprefix("class_")
    cons_phrase = _CLASS_VERB_PHRASE.get(cls, f"is class {cls}")
    return f"If {antecedent_phrase}, it {cons_phrase}."


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_rules(rules: pd.DataFrame, path: Path) -> None:
    """Persist rules with frozensets serialised as their formatted strings,
    so the CSV is round-trip readable in Excel / pandas."""
    if rules.empty:
        rules.to_csv(path, index=False)
        return
    out = rules.copy()
    out["antecedents"] = out["antecedents"].apply(_format_set)
    out["consequents"] = out["consequents"].apply(_format_set)
    out.to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Phase orchestration
# ---------------------------------------------------------------------------

def run_arm_phase(
    X_train_discrete: pd.DataFrame,
    y_train: pd.Series,
    out_dir: Path = ARM_DIR,
) -> dict:
    """Mine rules globally, fall back to per-class if any class is empty,
    save outputs, and return a summary dict for the pipeline runner.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    rules = mine_rules(X_train_discrete, y_train)
    rules_source = "global"

    classes_with_rules = set(rules["class_label"].unique()) if not rules.empty else set()
    missing = set(CLASS_LABELS) - classes_with_rules

    if missing:
        per_class = mine_rules_per_class(X_train_discrete, y_train)
        if not per_class.empty:
            extras = per_class[per_class["class_label"].isin(missing)]
            rules = pd.concat([rules, extras], ignore_index=True)
            rules_source = "global+per_class_fallback"

    save_rules(rules, out_dir / "rules_all.csv")

    top = top_n_per_class(rules, n=10)
    save_rules(top, out_dir / "rules_top10_per_class.csv")

    # H4 check: how many classes have ≥5 rules at confidence ≥ 0.70?
    if rules.empty:
        h4_counts = {label: 0 for label in CLASS_LABELS}
    else:
        strong = rules[rules["confidence"] >= 0.70]
        h4_counts = strong.groupby("class_label").size().reindex(CLASS_LABELS, fill_value=0).to_dict()
    h4_pass = all(count >= 5 for count in h4_counts.values())

    summary = {
        "n_rules_total": int(len(rules)),
        "n_rules_per_class": (
            rules.groupby("class_label").size().reindex(CLASS_LABELS, fill_value=0).to_dict()
            if not rules.empty
            else {label: 0 for label in CLASS_LABELS}
        ),
        "h4_strong_rules_per_class": h4_counts,
        "h4_pass": h4_pass,
        "source": rules_source,
    }

    with (out_dir / "summary.txt").open("w") as f:
        f.write("Association rule mining summary\n")
        f.write("=" * 35 + "\n")
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")
        f.write("\nTop rules per class (confidence ≥ {:.2f}):\n".format(APRIORI_MIN_CONFIDENCE))
        for label in CLASS_LABELS:
            f.write(f"\n--- {label} ---\n")
            sub = top[top["class_label"] == label] if not top.empty else top
            for _, r in sub.iterrows():
                f.write(
                    f"  conf={r['confidence']:.2f} sup={r['support']:.3f} lift={r['lift']:.2f}\n"
                    f"    {r['rule_english']}\n"
                )

    return summary
