"""Association rule mining using Apriori on user liked-movie baskets."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules


def mine_association_rules(
    basket_df: pd.DataFrame,
    min_support: float = 0.10,
    min_confidence: float = 0.50,
    max_len: int = 3,
) -> dict[str, Any]:
    """Run Apriori and extract association rules with support, confidence, and lift."""
    t0 = time.perf_counter()
    used_support = float(min_support)

    freq_itemsets = apriori(
        basket_df,
        min_support=used_support,
        use_colnames=True,
        max_len=max_len,
    )

    # Adaptive guard if support is too strict or too loose
    if len(freq_itemsets) > 15_000:
        used_support = max(used_support + 0.02, 0.12)
        freq_itemsets = apriori(
            basket_df,
            min_support=used_support,
            use_colnames=True,
            max_len=max_len,
        )

    if len(freq_itemsets) == 0:
        return {
            "frequent_itemsets": freq_itemsets,
            "rules": pd.DataFrame(),
            "used_min_support": used_support,
            "min_confidence": min_confidence,
            "runtime_seconds": round(time.perf_counter() - t0, 2),
        }

    rules = association_rules(
        freq_itemsets,
        metric="confidence",
        min_threshold=min_confidence,
    )

    if len(rules) < 20 and used_support > 0.08:
        used_support = 0.08
        freq_itemsets = apriori(
            basket_df,
            min_support=used_support,
            use_colnames=True,
            max_len=max_len,
        )
        rules = association_rules(
            freq_itemsets,
            metric="confidence",
            min_threshold=min_confidence,
        )

    if not rules.empty:
        rules = rules.copy()
        rules["antecedent_str"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
        rules["consequent_str"] = rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
        rules["rule_str"] = rules["antecedent_str"] + " -> " + rules["consequent_str"]
        rules = rules.sort_values(["lift", "confidence", "support"], ascending=False).reset_index(
            drop=True
        )

    runtime = round(time.perf_counter() - t0, 2)
    return {
        "frequent_itemsets": freq_itemsets,
        "rules": rules,
        "used_min_support": used_support,
        "min_confidence": min_confidence,
        "runtime_seconds": runtime,
    }
