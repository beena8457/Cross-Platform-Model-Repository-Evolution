from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from runtime_config import load_runtime_config, cfg_value, ensure_parent, ensure_parents
_RUNTIME_CONFIG = load_runtime_config()
import pandas as pd
from datetime import timedelta
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


INPUT_CSV = cfg_value(_RUNTIME_CONFIG, 'input_csv', 'data/rq3_cross_platform_temporal_analysis/merged_commit_level_with_time_differences.csv')


WINDOW_HOURS = float(cfg_value(_RUNTIME_CONFIG, "window_hours", 24))
MIN_SUPPORT = float(cfg_value(_RUNTIME_CONFIG, "min_support", 0.08))
MIN_CONFIDENCE = float(cfg_value(_RUNTIME_CONFIG, "min_confidence", 0.80))
MIN_LIFT = float(cfg_value(_RUNTIME_CONFIG, "min_lift", 1.5))
MAX_EXAMPLE_WINDOWS_PER_RULE = int(cfg_value(_RUNTIME_CONFIG, "max_example_windows_per_rule", 5))


BASKETS_CSV = cfg_value(_RUNTIME_CONFIG, 'baskets_csv', 'data/rq3_cross_platform_temporal_analysis/window_baskets.csv')
WINDOW_DETAILS_CSV = cfg_value(_RUNTIME_CONFIG, 'window_details_csv', 'data/rq3_cross_platform_temporal_analysis/window_commit_details.csv')
FREQ_ITEMSETS_CSV = cfg_value(_RUNTIME_CONFIG, 'frequent_itemsets_csv', 'results/rq3_cross_platform_temporal_analysis/frequent_itemsets.csv')
ALL_RULES_CSV = cfg_value(_RUNTIME_CONFIG, 'all_rules_csv', 'results/rq3_cross_platform_temporal_analysis/all_association_rules.csv')
CROSS_RULES_CSV = cfg_value(_RUNTIME_CONFIG, 'cross_rules_csv', 'results/rq3_cross_platform_temporal_analysis/cross_platform_association_rules.csv')
CROSS_RULES_EXAMPLES_CSV = cfg_value(_RUNTIME_CONFIG, 'cross_rules_examples_csv', 'results/rq3_cross_platform_temporal_analysis/cross_platform_association_rules_with_examples.csv')


df = pd.read_csv(INPUT_CSV)
df.columns = df.columns.str.strip()

print("First 5 rows:")
print(df.head())


required_cols = [
    'model_id', 'source', 'commit_hash', 'commit_message',
    'commit_datetime', 'file_path', 'category'
]
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")


df['model_id'] = df['model_id'].astype(str).str.strip()
df['source'] = df['source'].astype(str).str.strip().str.lower()
df['commit_hash'] = df['commit_hash'].astype(str).str.strip()
df['commit_message'] = df['commit_message'].astype(str).str.strip()
df['file_path'] = df['file_path'].astype(str).str.strip()
df['category'] = df['category'].astype(str).str.strip()

# normalize source values
df['source'] = df['source'].replace({
    'huggingface': 'hf',
    'gh': 'github'
})

# keep only github and hf rows
df = df[df['source'].isin(['github', 'hf'])].copy()

# parse commit datetime
df['commit_datetime'] = pd.to_datetime(df['commit_datetime'], errors='coerce')
df = df.dropna(subset=['commit_datetime']).copy()

# sort
df = df.sort_values(by=['model_id', 'commit_datetime']).reset_index(drop=True)

# preserve row id for tracing
df['row_id'] = df.index


# SLIDING WINDOW

def sliding_24h_groups(group_df, time_col='commit_datetime', window_hours=24):
    """
    Create sliding windows of at most 24 hours.
    Returns groups as ORIGINAL global dataframe indices.
    """
    g = group_df.sort_values(time_col).copy()
    original_indices = g.index.tolist()
    timestamps = g[time_col].tolist()

    n = len(timestamps)
    window = timedelta(hours=window_hours)
    groups = []

    end = 0
    last_kept_end = -1  # local inclusive end of last kept group

    for start in range(n):
        if end < start:
            end = start

        # end is exclusive
        while end < n and timestamps[end] - timestamps[start] <= window:
            end += 1

        current_end = end - 1  # inclusive

        # keep only groups that extend further right
        if current_end > last_kept_end:
            local_group = list(range(start, end))
            global_group = [original_indices[i] for i in local_group]
            groups.append(global_group)
            last_kept_end = current_end

    return groups


model_groups = {}

for model_id, group_df in df.groupby('model_id'):
    model_groups[model_id] = sliding_24h_groups(
        group_df,
        time_col='commit_datetime',
        window_hours=WINDOW_HOURS
    )

# debug first model
if len(model_groups) > 0:
    first_model = list(model_groups.keys())[0]
    print(f"\nExample groups for first model: {first_model}")
    for group in model_groups[first_model]:
        print(group)


# KEEP ONLY WINDOWS WITH BOTH GITHUB AND HF

final_groups = {}

for model_id, groups in model_groups.items():
    final_groups[model_id] = []
    for group in groups:
        group_lines = df.loc[group]
        if (
            len(group_lines) >= 2
            and 'github' in group_lines['source'].values
            and 'hf' in group_lines['source'].values
        ):
            final_groups[model_id].append(group)


# BUILD BASKETS
# One basket = one 24h window
# Each item = source_category
# Remove duplicates inside basket
# Remove nan-like categories
# Also keep detailed commit-level info

def clean_category_token(source, category):
    category = str(category).strip()

    if category == '' or category.lower() in ['nan', 'none', 'null']:
        return None

    return f"{source}_{category}"

baskets = []
basket_metadata = []
window_details = []

# maps basket_id -> basket item set
basket_itemsets = {}

basket_id_counter = 0

for model_id, groups in final_groups.items():
    for group_id, group in enumerate(groups):
        group_lines = df.loc[group].sort_values('commit_datetime')

        items = set()

        for _, row in group_lines.iterrows():
            source = row['source']
            raw_category = str(row['category'])

            for category in raw_category.split(','):
                token = clean_category_token(source, category)
                if token is not None:
                    items.add(token)

        has_github = any(x.startswith('github_') for x in items)
        has_hf = any(x.startswith('hf_') for x in items)

        if has_github and has_hf and len(items) >= 2:
            basket = sorted(items)
            baskets.append(basket)
            basket_itemsets[basket_id_counter] = set(basket)

            window_start = group_lines['commit_datetime'].min()
            window_end = group_lines['commit_datetime'].max()

            basket_metadata.append({
                'basket_id': basket_id_counter,
                'model_id': model_id,
                'group_id': group_id,
                'basket_size': len(basket),
                'window_start': window_start,
                'window_end': window_end,
                'basket_items': '; '.join(basket)
            })

            # detailed rows for this basket
            for _, row in group_lines.iterrows():
                window_details.append({
                    'basket_id': basket_id_counter,
                    'model_id': model_id,
                    'group_id': group_id,
                    'window_start': window_start,
                    'window_end': window_end,
                    'source': row['source'],
                    'commit_hash': row['commit_hash'],
                    'commit_message': row['commit_message'],
                    'author_name': row['author_name'] if 'author_name' in row else '',
                    'commit_datetime': row['commit_datetime'],
                    'file_path': row['file_path'],
                    'category': row['category']
                })

            basket_id_counter += 1

baskets_df = pd.DataFrame(basket_metadata)
ensure_parent(BASKETS_CSV)
baskets_df.to_csv(BASKETS_CSV, index=False)

window_details_df = pd.DataFrame(window_details)
ensure_parent(WINDOW_DETAILS_CSV)
window_details_df.to_csv(WINDOW_DETAILS_CSV, index=False)

print(f"\nTotal valid baskets: {len(baskets)}")

if len(baskets) == 0:
    print("No valid baskets found. Stop here.")
    raise SystemExit()


te = TransactionEncoder()
te_ary = te.fit(baskets).transform(baskets)
df2 = pd.DataFrame(te_ary, columns=te.columns_)

print("\nEncoded basket matrix (first 5 rows):")
print(df2.head())


frequent_itemsets = apriori(df2, min_support=MIN_SUPPORT, use_colnames=True)
frequent_itemsets = frequent_itemsets.sort_values(
    by=['support', 'itemsets'],
    ascending=[False, True]
)

print("\nFrequent itemsets:")
print(frequent_itemsets)

ensure_parent(FREQ_ITEMSETS_CSV)
frequent_itemsets.to_csv(FREQ_ITEMSETS_CSV, index=False)

if len(frequent_itemsets) == 0:
    print("No frequent itemsets found. Try lowering MIN_SUPPORT.")
    raise SystemExit()


# RULES

rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=MIN_CONFIDENCE
)

if len(rules) == 0:
    print("No rules found. Try lowering MIN_CONFIDENCE.")
    raise SystemExit()

# readable strings
rules['antecedents_str'] = rules['antecedents'].apply(lambda x: ', '.join(sorted(list(x))))
rules['consequents_str'] = rules['consequents'].apply(lambda x: ', '.join(sorted(list(x))))


def has_prefix(itemset, prefix):
    return any(item.startswith(prefix) for item in itemset)

def basket_supports_rule(basket_set, antecedents, consequents):
    union_items = set(antecedents).union(set(consequents))
    return union_items.issubset(basket_set)

def collect_rule_supporting_baskets(antecedents, consequents, basket_itemsets_dict):
    supporting = []
    for basket_id, itemset in basket_itemsets_dict.items():
        if basket_supports_rule(itemset, antecedents, consequents):
            supporting.append(basket_id)
    return supporting

def collapse_values(series):
    vals = []
    seen = set()

    for v in series:
        # skip NaN / None
        if pd.isna(v):
            continue

        v = str(v).strip()

        if v == '' or v.lower() in ['nan', 'none', 'null']:
            continue

        if v not in seen:
            seen.add(v)
            vals.append(v)

    return ' | '.join(vals)


# SAVE ALL RULES WITH SUPPORTING BASKETS COUNT

all_rules_rows = []

for _, row in rules.iterrows():
    supporting_baskets = collect_rule_supporting_baskets(
        row['antecedents'],
        row['consequents'],
        basket_itemsets
    )

    all_rules_rows.append({
        'antecedents_str': row['antecedents_str'],
        'consequents_str': row['consequents_str'],
        'support': row['support'],
        'confidence': row['confidence'],
        'lift': row['lift'],
        'supporting_baskets_count': len(supporting_baskets),
        'supporting_basket_ids': ', '.join(map(str, supporting_baskets[:20]))
    })

all_rules_df = pd.DataFrame(all_rules_rows).sort_values(
    by=['lift', 'confidence', 'support'],
    ascending=False
)

ensure_parent(ALL_RULES_CSV)
all_rules_df.to_csv(ALL_RULES_CSV, index=False)

print("\nAll rules:")
print(all_rules_df.head(20))

# CROSS-PLATFORM RULES
# Keep rules where one side contains github and the other contains hf

cross_rules = rules[
    (
        rules['antecedents'].apply(lambda x: has_prefix(x, 'github_')) &
        rules['consequents'].apply(lambda x: has_prefix(x, 'hf_'))
    )
    |
    (
        rules['antecedents'].apply(lambda x: has_prefix(x, 'hf_')) &
        rules['consequents'].apply(lambda x: has_prefix(x, 'github_'))
    )
].copy()

print("\nTotal rules:", len(rules))
print("Cross-platform candidate rules:", len(cross_rules))

if len(cross_rules) == 0:
    print("No cross-platform candidate rules found.")
    pd.DataFrame(columns=[
        'antecedents_str', 'consequents_str', 'support', 'confidence', 'lift'
    ]).to_csv(CROSS_RULES_CSV, index=False)

    pd.DataFrame(columns=[
        'antecedents_str', 'consequents_str', 'support', 'confidence', 'lift',
        'basket_id', 'model_id', 'group_id', 'window_start', 'window_end',
        'commit_hashes', 'commit_messages', 'file_paths', 'categories'
    ]).to_csv(CROSS_RULES_EXAMPLES_CSV, index=False)

    raise SystemExit()

# apply lift filter
cross_rules = cross_rules[cross_rules['lift'] >= MIN_LIFT].copy()

cross_rules['antecedents_str'] = cross_rules['antecedents'].apply(lambda x: ', '.join(sorted(list(x))))
cross_rules['consequents_str'] = cross_rules['consequents'].apply(lambda x: ', '.join(sorted(list(x))))

final_cross_rules = cross_rules[
    ['antecedents_str', 'consequents_str', 'support', 'confidence', 'lift']
].copy()

# add supporting baskets count
support_counts = []
for _, row in cross_rules.iterrows():
    supporting_baskets = collect_rule_supporting_baskets(
        row['antecedents'],
        row['consequents'],
        basket_itemsets
    )
    support_counts.append({
        'antecedents_str': row['antecedents_str'],
        'consequents_str': row['consequents_str'],
        'supporting_baskets_count': len(supporting_baskets),
        'supporting_basket_ids': ', '.join(map(str, supporting_baskets[:20]))
    })

support_counts_df = pd.DataFrame(support_counts)

final_cross_rules = final_cross_rules.merge(
    support_counts_df,
    on=['antecedents_str', 'consequents_str'],
    how='left'
).sort_values(by=['lift', 'confidence', 'support'], ascending=False)

print("\nCross-platform rules only:")
print(final_cross_rules)

ensure_parent(CROSS_RULES_CSV)
final_cross_rules.to_csv(CROSS_RULES_CSV, index=False)


# CROSS-RULE EXAMPLES WITH COMMIT MESSAGE / FILE PATH / CATEGORY

example_rows = []

for _, rule_row in cross_rules.iterrows():
    antecedents = rule_row['antecedents']
    consequents = rule_row['consequents']
    antecedents_str = rule_row['antecedents_str']
    consequents_str = rule_row['consequents_str']

    supporting_baskets = collect_rule_supporting_baskets(
        antecedents,
        consequents,
        basket_itemsets
    )

    supporting_baskets = supporting_baskets[:MAX_EXAMPLE_WINDOWS_PER_RULE]

    for basket_id in supporting_baskets:
        basket_meta = baskets_df[baskets_df['basket_id'] == basket_id].iloc[0]
        basket_commits = window_details_df[window_details_df['basket_id'] == basket_id].copy()

        example_rows.append({
            'antecedents_str': antecedents_str,
            'consequents_str': consequents_str,
            'support': rule_row['support'],
            'confidence': rule_row['confidence'],
            'lift': rule_row['lift'],
            'basket_id': basket_id,
            'model_id': basket_meta['model_id'],
            'group_id': basket_meta['group_id'],
            'window_start': basket_meta['window_start'],
            'window_end': basket_meta['window_end'],
            'basket_items': basket_meta['basket_items'],
            'commit_hashes': collapse_values(basket_commits['commit_hash']),
            'commit_messages': collapse_values(basket_commits['commit_message']),
            'file_paths': collapse_values(basket_commits['file_path']),
            'categories': collapse_values(basket_commits['category'])
        })

cross_examples_df = pd.DataFrame(example_rows).sort_values(
    by=['lift', 'confidence', 'support'],
    ascending=False
)

ensure_parent(CROSS_RULES_EXAMPLES_CSV)
cross_examples_df.to_csv(CROSS_RULES_EXAMPLES_CSV, index=False)

print("\nSaved files:")
print(f"- {BASKETS_CSV}")
print(f"- {WINDOW_DETAILS_CSV}")
print(f"- {FREQ_ITEMSETS_CSV}")
print(f"- {ALL_RULES_CSV}")
print(f"- {CROSS_RULES_CSV}")
print(f"- {CROSS_RULES_EXAMPLES_CSV}")
