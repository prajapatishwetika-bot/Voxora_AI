"""
Voxora Brain - smarter talking & chatting engine.

Drop-in replacement for: make_insights, ask_local_question, ai_answer.
Nothing else in the app (UI, charts, audio, translation) is touched.

What is new
-----------
1. Deep local analyst (works with NO API key): understands column names (fuzzy),
   category values, top/bottom N, filters, comparisons, trends, forecasts,
   correlations, outliers, shares, data quality, follow-up questions,
   and Hindi / other Indian-language questions (auto-translated).
2. Gemini / Ollama get a rich "data brief" (schema, stats, group tables,
   time series, correlations, findings), the chat history, and a verified
   answer computed by Python, so the LLM explains real numbers instead of guessing.
3. Smarter written/narrated insights (trend, concentration, correlation, outliers).
"""
import re
import difflib
import warnings

import numpy as np
import pandas as pd
import requests
import streamlit as st

# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
_HOW_WORD = {'sum': 'total', 'mean': 'average', 'median': 'median', 'rows': 'record count',
             'max': 'maximum', 'min': 'minimum', 'count': 'count'}

_SCRIPTS = {  # unicode block -> Google language code
    'hi': (0x0900, 0x097F), 'bn': (0x0980, 0x09FF), 'pa': (0x0A00, 0x0A7F), 'gu': (0x0A80, 0x0AFF),
    'ta': (0x0B80, 0x0BFF), 'te': (0x0C00, 0x0C7F), 'kn': (0x0C80, 0x0CFF), 'ml': (0x0D00, 0x0D7F),
}


def _fmt(x):
    if x is None:
        return 'n/a'
    try:
        if pd.isna(x):
            return 'n/a'
    except Exception:
        pass
    if isinstance(x, (int, np.integer)):
        return f'{int(x):,}'
    x = float(x)
    if abs(x) >= 100000 or float(x).is_integer():
        return f'{x:,.0f}'
    return f'{x:,.2f}'


def _chg(a, b):
    try:
        if a is None or b is None or pd.isna(a) or pd.isna(b) or a == 0:
            return None
        return (b - a) / abs(a) * 100
    except Exception:
        return None


def _pct(v):
    return 'n/a' if v is None else f'{v:+.1f}%'


def _norm(s):
    return re.sub(r'[^a-z0-9\u0900-\u0dff]+', ' ', str(s).lower()).strip()


def _to_dt(s):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return pd.to_datetime(s, errors='coerce')


def _script_lang(text):
    for ch in text:
        o = ord(ch)
        for code, (lo, hi) in _SCRIPTS.items():
            if lo <= o <= hi:
                return code
    return None


def _is_id_like(df, c):
    n = _norm(c)
    if re.search(r'(^id$|\bid$|^id\b|^index$|^sr no$|^s no$|^serial)', n):
        return True
    s = df[c].dropna()
    return bool(pd.api.types.is_integer_dtype(s) and len(s) > 20 and s.nunique() == len(s) and s.is_monotonic_increasing)


def _default_metric(numeric):
    for term in ['revenue', 'sales', 'amount', 'profit', 'price', 'cost', 'quantity', 'total']:
        for col in numeric:
            if term in str(col).lower():
                return col
    return numeric[0] if numeric else None


def _profile(df):
    all_numeric = df.select_dtypes(include=np.number).columns.tolist()
    numeric = [c for c in all_numeric if not _is_id_like(df, c)] or all_numeric
    dates, cats = [], []
    for col in df.columns:
        if col in all_numeric:
            continue
        s = df[col].dropna()
        if s.empty:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            dates.append(col)
            continue
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            hint = any(t in str(col).lower() for t in ('date', 'time', 'month', 'day'))
            parsed = _to_dt(s.head(500))
            if parsed.notna().mean() >= (0.7 if hint else 0.9):
                dates.append(col)
                continue
        if (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])
                or pd.api.types.is_bool_dtype(df[col]) or isinstance(df[col].dtype, pd.CategoricalDtype)):
            u = int(s.nunique())
            if 1 < u <= min(50, max(10, int(len(df) * 0.5))):
                cats.append(col)
    return {'all_numeric': all_numeric, 'numeric': numeric, 'cats': cats, 'dates': dates}


def _mentioned(question, cols):
    """Columns mentioned in the question (exact, plural, multi-word, fuzzy)."""
    qn = ' ' + _norm(question) + ' '
    toks = set(qn.split())
    strong, weak = [], []
    for c in cols:
        n = _norm(c)
        if not n:
            continue
        pos = qn.find(' ' + n + ' ')
        if pos < 0 and n.endswith('s'):
            pos = qn.find(' ' + n[:-1] + ' ')
        if pos < 0 and not n.endswith('s'):
            pos = qn.find(' ' + n + 's ')
        words = n.split()
        if pos < 0 and len(words) > 1 and all(w in toks or w.rstrip('s') in toks for w in words):
            pos = qn.find(' ' + words[0])
        if pos < 0 and len(words) == 1 and len(n) >= 4:
            for t in toks:
                if len(t) >= 4 and difflib.SequenceMatcher(None, t, n).ratio() >= 0.86:
                    pos = qn.find(' ' + t + ' ')
                    break
        if pos >= 0:
            strong.append((pos, c))
            continue
        if len(words) > 1:
            for w in words:
                if len(w) >= 5 and (w in toks or w.rstrip('s') in toks):
                    weak.append((qn.find(' ' + w), c))
                    break
    out = [c for _, c in sorted(strong, key=lambda x: x[0])]
    out += [c for _, c in sorted(weak, key=lambda x: x[0]) if c not in out]
    return out


def _value_hits(question, df, cats):
    ql = ' ' + _norm(question) + ' '
    out = {}
    for c in cats:
        vals = df[c].dropna().astype(str).unique()[:400]
        hit = [v for v in vals if len(_norm(v)) >= 2 and (' ' + _norm(v) + ' ') in ql]
        if hit:
            out[c] = sorted(hit, key=lambda v: ql.find(' ' + _norm(v) + ' '))
    return out


def _intents(q):
    def h(*w):
        return any(x in q for x in w)
    return {
        'count': h('how many', 'count', 'number of', 'kitne', 'kitni'),
        'total': h('total', 'sum', 'overall', 'kul ', 'combined', 'in all'),
        'avg': h('average', 'mean', 'avg', 'typical', 'ausat'),
        'median': h('median'),
        'high': h('highest', 'maximum', 'max', 'best', 'top', 'most', 'largest', 'biggest', 'leading',
                  'sabse zyada', 'sabse jyada', 'peak', 'greatest'),
        'low': h('lowest', 'minimum', ' min', 'worst', 'least', 'smallest', 'bottom', 'fewest', 'sabse kam', 'weakest'),
        'trend': h('trend', 'over time', 'growth', 'growing', 'grow', 'declin', 'monthly', 'month', 'yearly', 'year',
                   'quarter', 'weekly', 'daily', 'increase', 'decrease', 'forecast', 'predict', 'projection', 'next',
                   'seasonal', 'trajectory'),
        'forecast': h('forecast', 'predict', 'projection', 'next', 'future', 'expect'),
        'corr': h('correlat', 'relationship', 'related', 'relate', 'impact', 'affect', 'influence', 'driver',
                  'depend', 'association', 'linked'),
        'compare': h(' vs ', 'versus', 'compare', 'comparison', 'difference', 'between'),
        'outlier': h('outlier', 'anomal', 'unusual', 'abnormal', 'spike', 'strange', 'suspicious'),
        'quality': h('missing', 'null', 'blank', 'duplicate', 'clean', 'quality', 'empty', 'nan'),
        'summary': h('summary', 'summarize', 'summarise', 'overview', 'describe', 'tell me about', 'insight',
                     'key finding', 'what stands out', 'analyse', 'analyze', 'about this data', 'about the data'),
        'share': h('share', 'percent', 'percentage', 'contribution', 'proportion', '%', 'split', 'mix', 'breakdown'),
        'reco': h('recommend', 'suggest', 'should', 'improve', 'action', 'strategy', 'why', 'how can', 'how to',
                  'boost', 'focus', 'what next', 'advice'),
        'schema': h('column', 'field', 'schema', 'what data', 'variables'),
        'rows': bool(re.search(r'\b(rows?|records?|entries|observations)\b', q)),
    }


# ----------------------------------------------------------------------------
# Core computations
# ----------------------------------------------------------------------------
def _time_series(df, dcol, m, how='sum'):
    d = df[[dcol, m]].copy()
    d[dcol] = _to_dt(d[dcol])
    d = d.dropna()
    if d.empty:
        return None, None, None
    span = (d[dcol].max() - d[dcol].min()).days
    freq, unit = ('D', 'day') if span <= 45 else ('W', 'week') if span <= 180 else \
        ('MS', 'month') if span <= 1500 else ('QS', 'quarter')
    g = d.groupby(pd.Grouper(key=dcol, freq=freq))[m]
    s = g.agg(how)
    s = s[g.count() > 0].dropna()
    return s, freq, unit


def _plabel(ts, freq):
    if freq == 'QS':
        return f'Q{ts.quarter} {ts.year}'
    if freq == 'MS':
        return ts.strftime('%b %Y')
    return ts.strftime('%d %b %Y')


def _trend_stats(s):
    n = len(s)
    x = np.arange(n)
    y = s.values.astype(float)
    slope, intercept = np.polyfit(x, y, 1) if n >= 2 else (0.0, float(y[0]) if n else 0.0)
    mean = float(np.mean(np.abs(y))) if n else 0.0
    rel = slope * (n - 1) / mean if mean else 0.0
    direction = 'upward' if rel > 0.1 else 'downward' if rel < -0.1 else 'broadly flat'
    return slope, intercept, direction


def _corr_pairs(df, cols):
    cols = [c for c in cols if df[c].nunique(dropna=True) > 1]
    if len(cols) < 2:
        return []
    c = df[cols].corr(numeric_only=True)
    pairs = []
    for i, a in enumerate(c.columns):
        for b in c.columns[i + 1:]:
            v = c.loc[a, b]
            if pd.notna(v):
                pairs.append((a, b, float(v)))
    return sorted(pairs, key=lambda p: -abs(p[2]))


def _strength(r):
    a = abs(r)
    return 'very strong' if a >= .8 else 'strong' if a >= .6 else 'moderate' if a >= .4 else 'weak' if a >= .2 else 'negligible'


def _outliers(s):
    s = s.dropna()
    if len(s) < 8:
        return None
    q1, q3 = s.quantile(.25), s.quantile(.75)
    iqr = q3 - q1
    if iqr == 0:
        return None
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out = s[(s < lo) | (s > hi)]
    return out if len(out) else s.iloc[0:0]


# ----------------------------------------------------------------------------
# Findings (used by make_insights and by the LLM brief)
# ----------------------------------------------------------------------------
def _findings(df, limit=12):
    P = _profile(df)
    m = _default_metric(P['numeric'])
    out = [f'The dataset contains {len(df):,} rows and {len(df.columns)} columns.']
    if m:
        s = df[m].dropna()
        if len(s):
            out.append(f'{m} totals {s.sum():,.2f}, with an average of {s.mean():,.2f}.')
            out.append(f'The highest {m} value is {s.max():,.2f}; the lowest is {s.min():,.2f}.')
            if len(s) > 1:
                out.append(f'The standard deviation for {m} is {s.std():,.2f}.')
                med = s.median()
                if med and abs(s.mean() - med) / abs(med) > 0.25:
                    out.append(f'The average {m} differs noticeably from its median ({med:,.2f}), '
                               f'which suggests a skewed distribution or a few extreme values.')
    for col in P['cats'][:3]:
        counts = df[col].astype(str).value_counts()
        if not len(counts):
            continue
        out.append(f'The most frequent {col} is {counts.index[0]} ({counts.iloc[0]} records).')
        if m:
            grp = df.groupby(col, dropna=True)[m].sum().sort_values(ascending=False)
            if len(grp) > 1:
                tot = grp.sum()
                line = f'By total {m}, {grp.index[0]} is the leading {col} group ({grp.iloc[0]:,.2f}'
                if tot > 0 and (grp >= 0).all():
                    line += f', {grp.iloc[0] / tot * 100:.1f}% of the total'
                line += f'), while {grp.index[-1]} is the lowest ({grp.iloc[-1]:,.2f}).'
                out.append(line)
    if m and P['dates']:
        s, freq, unit = _time_series(df, P['dates'][0], m)
        if s is not None and len(s) >= 3:
            _, _, direction = _trend_stats(s)
            ch = _chg(s.iloc[0], s.iloc[-1])
            line = f'Over time, {m} is trending {direction}'
            if ch is not None:
                line += f' ({_pct(ch)} from {_plabel(s.index[0], freq)} to {_plabel(s.index[-1], freq)})'
            out.append(line + f'. The best {unit} was {_plabel(s.idxmax(), freq)}.')
    pairs = _corr_pairs(df, P['numeric'])
    if pairs and abs(pairs[0][2]) >= 0.5:
        a, b, r = pairs[0]
        out.append(f'{a} and {b} show a {_strength(r)} {"positive" if r > 0 else "negative"} relationship '
                   f'(correlation {r:.2f}).')
    if m:
        o = _outliers(df[m])
        if o is not None and len(o):
            out.append(f'{len(o)} unusual {m} values (outliers) were detected, the most extreme being {_fmt(o.loc[o.abs().idxmax()])}.')
    miss, dup = int(df.isna().sum().sum()), int(df.duplicated().sum())
    if miss:
        out.append(f'There are {miss:,} missing cells.')
    if dup:
        out.append(f'There are {dup:,} duplicate rows.')
    return out[:limit]


def make_insights(df, numeric=None, categorical=None):
    try:
        return _findings(df)
    except Exception:
        return [f'The dataset contains {len(df):,} rows and {len(df.columns)} columns.']


# ----------------------------------------------------------------------------
# Local answer handlers
# ----------------------------------------------------------------------------
def _suggest_questions(df, P):
    m = _default_metric(P['numeric'])
    qs = []
    if m and P['cats']:
        qs += [f'Which {P["cats"][0]} has the highest {m}?', f'Show top 3 {P["cats"][0]} by {m}']
    if m and P['dates']:
        qs.append(f'What is the trend of {m} over time?')
    if len(P['numeric']) >= 2:
        qs.append(f'Is {P["numeric"][0]} correlated with {P["numeric"][1]}?')
    if m:
        qs.append(f'Are there any outliers in {m}?')
    qs.append('Give me a summary and recommendations')
    return qs[:5]


def _quality_answer(df, named):
    if named:
        lines = []
        for c in named[:4]:
            k = int(df[c].isna().sum())
            lines.append(f'- **{c}**: {k:,} missing ({k / max(len(df), 1) * 100:.1f}%), {df[c].nunique():,} unique values')
        return 'Column quality:\n' + '\n'.join(lines)
    miss = df.isna().sum()
    tot, dup = int(miss.sum()), int(df.duplicated().sum())
    lines = [f'Data quality check: **{tot:,}** missing cells and **{dup:,}** duplicate rows out of {len(df):,} rows.']
    worst = miss[miss > 0].sort_values(ascending=False).head(5)
    if len(worst):
        lines.append('Columns with the most missing values:')
        lines += [f'- {c}: {int(v):,} ({v / len(df) * 100:.1f}%)' for c, v in worst.items()]
    const = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if const:
        lines.append('Constant columns (no information): ' + ', '.join(map(str, const[:5])))
    if tot == 0 and dup == 0:
        lines.append('The data looks clean.')
    elif tot:
        lines.append('Tip: fill or drop the sparse columns before relying on averages from them.')
    return '\n'.join(lines)


def _describe_column(df, c, P):
    s = df[c].dropna()
    if c in P['all_numeric']:
        return (f'**{c}** (numeric): {len(s):,} values, total {_fmt(s.sum())}, mean {_fmt(s.mean())}, '
                f'median {_fmt(s.median())}, min {_fmt(s.min())}, max {_fmt(s.max())}, std {_fmt(s.std())}.')
    if c in P['dates']:
        d = _to_dt(s).dropna()
        return f'**{c}** (date): from {d.min():%d %b %Y} to {d.max():%d %b %Y}, {d.nunique():,} distinct dates.'
    vc = s.astype(str).value_counts()
    lines = [f'**{c}** (category): {len(vc):,} unique values. Most common:']
    lines += [f'- {k}: {v:,} ({v / len(s) * 100:.1f}%)' for k, v in vc.head(6).items()]
    return '\n'.join(lines)


def _corr_answer(df, P, mcols, I):
    nums = P['numeric']
    if len(nums) < 2:
        return 'I need at least two numeric columns to measure relationships.'
    named = [c for c in mcols if c in nums]
    if len(named) >= 2:
        a, b = named[0], named[1]
        d = df[[a, b]].dropna()
        if len(d) < 3 or d[a].nunique() < 2 or d[b].nunique() < 2:
            return f'Not enough varied data to measure the relationship between {a} and {b}.'
        r = float(d[a].corr(d[b]))
        slope, _ = np.polyfit(d[a].astype(float), d[b].astype(float), 1)
        return (f'**{a} vs {b}**: {_strength(r)} {"positive" if r > 0 else "negative"} correlation (r = {r:.2f}, '
                f'R² = {r * r:.2f}, {len(d):,} rows).\n\n'
                f'On average, each +1 in {a} goes with about {slope:+,.2f} in {b}. '
                f'Correlation shows association, not proof of cause.')
    if len(named) == 1:
        a = named[0]
        pairs = [p for p in _corr_pairs(df, nums) if a in p[:2]][:4]
        if not pairs:
            return f'No measurable relationships found for {a}.'
        lines = [f'Strongest relationships with **{a}**:']
        for x, y, r in pairs:
            other = y if x == a else x
            lines.append(f'- {other}: {_strength(r)} {"positive" if r > 0 else "negative"} (r = {r:.2f})')
        lines.append('Correlation is not causation, so test the top driver before acting on it.')
        return '\n'.join(lines)
    pairs = _corr_pairs(df, nums)[:5]
    if not pairs:
        return 'No measurable relationships between the numeric columns.'
    lines = ['Strongest relationships between numeric columns:']
    lines += [f'- {a} & {b}: {_strength(r)} {"positive" if r > 0 else "negative"} (r = {r:.2f})' for a, b, r in pairs]
    return '\n'.join(lines)


def _outlier_answer(df, P, mcols):
    cols = [c for c in mcols if c in P['numeric']] or [_default_metric(P['numeric'])]
    cols = [c for c in cols if c]
    if not cols:
        return 'There are no numeric columns to check for outliers.'
    lines = []
    for c in cols[:2]:
        o = _outliers(df[c])
        if o is None:
            lines.append(f'**{c}**: not enough variation or data to detect outliers.')
            continue
        if not len(o):
            lines.append(f'**{c}**: no outliers found (IQR rule), values are fairly consistent.')
            continue
        top = o.reindex(o.abs().sort_values(ascending=False).index).head(3)
        lines.append(f'**{c}**: {len(o):,} outliers ({len(o) / df[c].notna().sum() * 100:.1f}% of rows). Most extreme:')
        for idx, v in top.items():
            ctx = ', '.join(f'{k}: {df.loc[idx, k]}' for k in P['cats'][:2] if pd.notna(df.loc[idx, k]))
            lines.append(f'- {_fmt(v)}' + (f' ({ctx})' if ctx else ''))
    return '\n'.join(lines)


def _trend_answer(df, P, m, how, I, dcol):
    s, freq, unit = _time_series(df, dcol, m, how if how in ('sum', 'mean', 'median') else 'sum')
    if s is None or not len(s):
        return None
    w = _HOW_WORD.get(how if how in ('sum', 'mean', 'median') else 'sum')
    if len(s) == 1:
        return f'There is only one {unit} of data ({_plabel(s.index[0], freq)}): {w} {m} is {_fmt(s.iloc[0])}.'
    n = len(s)
    slope, intercept, direction = _trend_stats(s)
    ch = _chg(s.iloc[0], s.iloc[-1])
    last_ch = _chg(s.iloc[-2], s.iloc[-1])
    lines = [f'**{w.capitalize()} {m} per {unit}** is trending **{direction}** from {_plabel(s.index[0], freq)} '
             f'({_fmt(s.iloc[0])}) to {_plabel(s.index[-1], freq)} ({_fmt(s.iloc[-1])})'
             + (f', a change of {_pct(ch)}.' if ch is not None else '.')]
    if last_ch is not None:
        lines.append(f'- Latest {unit} vs the previous one: {_pct(last_ch)}.')
    lines.append(f'- Best {unit}: {_plabel(s.idxmax(), freq)} ({_fmt(s.max())}); weakest: {_plabel(s.idxmin(), freq)} ({_fmt(s.min())}).')
    mean = s.mean()
    if mean and n >= 4:
        cv = s.std() / abs(mean) * 100
        lines.append(f'- Volatility: {"high" if cv > 40 else "moderate" if cv > 15 else "low"} (variation about {cv:.0f}% of the average).')
    if n >= 4 and (I['forecast'] or I['reco']):
        off = {'D': pd.DateOffset(days=1), 'W': pd.DateOffset(weeks=1), 'MS': pd.DateOffset(months=1),
               'QS': pd.DateOffset(months=3)}[freq]
        nxt = intercept + slope * n
        lines.append(f'- Rough linear projection for {_plabel(s.index[-1] + off, freq)}: about **{_fmt(nxt)}** '
                     f'(indicative only, based on {n} {unit}s).')
    elif n < 4 and I['forecast']:
        lines.append('- Too few periods for a reliable forecast (need at least 4).')
    return '\n'.join(lines)


def _compare_answer(df, col, vals, m):
    rows = []
    for v in vals[:4]:
        sub = df[df[col].astype(str) == v]
        rows.append((v, len(sub), sub[m].sum() if m else None, sub[m].mean() if m else None))
    if not m:
        return f'Record counts by {col}: ' + ', '.join(f'{v} = {n:,}' for v, n, _, _ in rows) + '.'
    lines = [f'**Comparison within {col}** (metric: {m})', '', f'| {col} | Records | Total {m} | Average {m} |', '|---|---|---|---|']
    lines += [f'| {v} | {n:,} | {_fmt(t)} | {_fmt(a)} |' for v, n, t, a in rows]
    by_tot = sorted(rows, key=lambda r: -(r[2] or 0))
    by_avg = sorted(rows, key=lambda r: -(r[3] or 0))
    gap = _chg(by_tot[1][2], by_tot[0][2])
    lines.append('')
    lines.append(f'**{by_tot[0][0]}** leads on total {m}' + (f' ({_pct(gap)} vs {by_tot[1][0]})' if gap is not None else '') + '.')
    if by_avg[0][0] != by_tot[0][0]:
        lines.append(f'But **{by_avg[0][0]}** has the higher average {m} per record, so the leader on total is driven by volume.')
    return '\n'.join(lines)


def _grouped_answer(sub, g, m, how, n, asc, explicit, note):
    if how == 'rows' or m is None:
        t = sub[g].dropna().astype(str).value_counts()
        how = 'rows'
    else:
        d = sub[[g, m]].dropna()
        if d.empty:
            return None
        t = d.groupby(g, observed=True)[m].agg(how if how in ('sum', 'mean', 'median') else 'sum')
        how = how if how in ('sum', 'mean', 'median') else 'sum'
    t = t.dropna()
    if t.empty:
        return None
    t = t.sort_values(ascending=asc)
    label = 'number of records' if how == 'rows' else f'{_HOW_WORD[how]} {m}'
    tot = t.sum() if how in ('sum', 'rows') else None
    ok = tot is not None and tot > 0 and bool((t >= 0).all())

    def sh(v):
        return f' ({v / tot * 100:.1f}%)' if ok else ''
    lines = []
    if explicit:
        lines.append(f'**{t.index[0]}** has the {"lowest" if asc else "highest"} {label} by {g}: **{_fmt(t.iloc[0])}**{sh(t.iloc[0])}.')
        if len(t) > 1:
            gap = _chg(t.iloc[1], t.iloc[0]) if not asc else _chg(t.iloc[0], t.iloc[1])
            extra = f' ({abs(gap):.1f}% {"above" if not asc else "below"} it)' if gap is not None else ''
            lines.append(f'Next is {t.index[1]} at {_fmt(t.iloc[1])}{extra}.')
    else:
        lead = t.iloc[-1] if asc else t.iloc[0]
        lines.append(f'**{label.capitalize()} by {g}** (leader: {t.index[-1] if asc else t.index[0]} at {_fmt(lead)}):')
    show = t.head(n if explicit else 10)
    if len(show) > 1 or not explicit:
        lines.append('')
        lines += [f'{i}. {k}: {_fmt(v)}{sh(v)}' for i, (k, v) in enumerate(show.items(), 1)]
    if explicit and len(t) > n:
        lines.append(f'\n{"Highest" if asc else "Lowest"}: {t.index[-1]} ({_fmt(t.iloc[-1])}).')
    if ok and len(t) >= 3 and not asc:
        top2 = t.iloc[:2].sum() / tot * 100
        if top2 >= 60:
            lines.append(f'\nConcentration note: the top 2 {g} groups make up {top2:.0f}% of the total.')
    if note:
        lines.append(f'\n_{note}_')
    return '\n'.join(lines)


def _subset_answer(df, sub, vhits, m, how, P):
    desc = ' and '.join(f'{c} = {", ".join(v)}' for c, v in vhits.items())
    lines = [f'For **{desc}**: {len(sub):,} records ({len(sub) / max(len(df), 1) * 100:.1f}% of all rows).']
    if m and len(sub):
        s = sub[m].dropna()
        ov = df[m].dropna()
        lines.append(f'- Total {m}: {_fmt(s.sum())}' + (f' ({s.sum() / ov.sum() * 100:.1f}% of overall)' if ov.sum() > 0 and (ov >= 0).all() else ''))
        dv = _chg(ov.mean(), s.mean())
        lines.append(f'- Average {m}: {_fmt(s.mean())}' + (f' ({_pct(dv)} vs overall average {_fmt(ov.mean())})' if dv is not None else ''))
        lines.append(f'- Median {m}: {_fmt(s.median())}; range {_fmt(s.min())} to {_fmt(s.max())}')
        if len(vhits) == 1 and len(next(iter(vhits.values()))) == 1:
            col = next(iter(vhits))
            t = df.groupby(col, observed=True)[m].sum().sort_values(ascending=False)
            val = next(iter(vhits.values()))[0]
            if val in t.index.astype(str):
                rank = list(t.index.astype(str)).index(val) + 1
                lines.append(f'- Ranks **#{rank} of {len(t)}** {col} groups by total {m}.')
    return '\n'.join(lines)


def _advice(df, P, m):
    lines = ['**What the data suggests**']
    for f in _findings(df, 9)[1:]:
        lines.append(f'- {f}')
    acts = []
    if m and P['cats']:
        g = P['cats'][0]
        grp = df.groupby(g)[m].sum().sort_values(ascending=False)
        if len(grp) > 2 and grp.sum() > 0 and (grp >= 0).all():
            if grp.iloc[0] / grp.sum() > 0.4:
                acts.append(f'Reduce dependence on **{grp.index[0]}** ({grp.iloc[0] / grp.sum() * 100:.0f}% of {m}); grow other {g} groups.')
            acts.append(f'Investigate why **{grp.index[-1]}** lags behind and copy what works in **{grp.index[0]}**.')
    if m and P['dates']:
        s, freq, unit = _time_series(df, P['dates'][0], m)
        if s is not None and len(s) >= 3:
            _, _, d = _trend_stats(s)
            if d == 'downward':
                acts.append(f'{m} is falling. Review what changed after {_plabel(s.idxmax(), freq)}.')
            elif d == 'upward':
                acts.append(f'{m} is rising. Identify the drivers and protect them.')
    pairs = _corr_pairs(df, P['numeric'])
    if m and pairs:
        rel = [p for p in pairs if m in p[:2] and abs(p[2]) >= 0.6]
        if rel:
            a, b, r = rel[0]
            other = b if a == m else a
            acts.append(f'**{other}** moves closely with {m} (r = {r:.2f}). Test changing it in a small experiment.')
    if acts:
        lines.append('\n**Suggested next steps**')
        lines += [f'{i}. {a}' for i, a in enumerate(acts[:3], 1)]
    lines.append('\n_These are data patterns, not proof of cause. Validate before big decisions._')
    return '\n'.join(lines)


def local_answer(question, df, history=None):
    """Return (answer_text, matched). matched=False means the generic help text was returned."""
    P = _profile(df)
    q = question.lower().strip()
    I = _intents(q)
    num, cats, dates, allnum = P['numeric'], P['cats'], P['dates'], P['all_numeric']

    if re.fullmatch(r'(hi+|hello+|hey+|namaste|thanks?|thank you|ok(ay)?|good (morning|evening))\W*', q):
        return 'Hello! Ask me anything about your data, for example: ' + ' | '.join(_suggest_questions(df, P)[:3]), True
    if re.search(r'(what can you do|help me|how do i use|what.*ask)', q):
        return 'I can rank and compare groups, filter by values, track trends and forecasts, find correlations and outliers, check data quality and give recommendations. Try: ' + ' | '.join(_suggest_questions(df, P)), True

    mcols = _mentioned(question, allnum)
    ccols = _mentioned(question, cats)
    dcols = _mentioned(question, dates)
    allc = _mentioned(question, list(df.columns))
    vhits = _value_hits(question, df, cats)

    # Follow-up questions ("and by region?", "what about South?") inherit context.
    short = len(q.split()) <= 8
    if history and short and not (mcols or ccols or vhits) and (
            re.match(r'^(and|also|what about|how about|aur|ok|then|now)\b', q) or not any(I.values())):
        for item in reversed(history):
            if item.get('role') != 'user' or item.get('content', '').strip().lower() == q:
                continue
            pm, pc = _mentioned(item['content'], allnum), _mentioned(item['content'], cats)
            if pm or pc:
                mcols, ccols = pm, pc
                break

    m = mcols[0] if mcols and mcols[0] in num + allnum else _default_metric(num)
    how = ('median' if I['median'] else 'mean' if I['avg'] else 'rows' if (I['count'] and not mcols) else 'sum')

    # 1) data quality
    if I['quality']:
        return _quality_answer(df, [c for c in allc]), True
    # 2) schema
    if I['rows'] and not (mcols or ccols or vhits):
        return (f'The dataset has **{len(df):,} rows** and **{len(df.columns)} columns** '
                f'({len(allnum)} numeric, {len(cats)} categorical, {len(dates)} date).'), True
    if I['schema'] and not (mcols or ccols):
        parts = [f'- {c} ({"number" if c in allnum else "date" if c in dates else "category" if c in cats else "text"})' for c in df.columns[:40]]
        return f'The dataset has {len(df.columns)} columns:\n' + '\n'.join(parts), True
    # 3) relationships
    if I['corr']:
        return _corr_answer(df, P, mcols, I), True
    # 4) outliers
    if I['outlier']:
        return _outlier_answer(df, P, mcols), True
    # 5) trends / forecast
    if I['trend'] and m and (dates or dcols):
        t = _trend_answer(df, P, m, how, I, (dcols or dates)[0])
        if t:
            return t, True
    elif I['trend'] and not dates and not (ccols or vhits) and (I['forecast'] or 'trend' in q or 'over time' in q):
        return 'I could not find a date column, so I cannot analyse trends over time. Add a date column or ask for a comparison by category.', True

    # 6) compare two values of the same category
    if I['compare'] or any(len(v) >= 2 for v in vhits.values()):
        for col, vals in vhits.items():
            if len(vals) >= 2:
                return _compare_answer(df, col, vals, m), True
        if len([c for c in mcols if c in allnum]) >= 2 and I['compare']:
            a, b = mcols[0], mcols[1]
            r = df[a].corr(df[b])
            return (f'**{a} vs {b}**: total {_fmt(df[a].sum())} vs {_fmt(df[b].sum())}; average {_fmt(df[a].mean())} vs {_fmt(df[b].mean())}'
                    + (f'; ratio {df[a].sum() / df[b].sum():.2f}' if df[b].sum() else '')
                    + (f'; correlation {r:.2f}.' if pd.notna(r) else '.')), True

    # 7) filters, grouping, ranking
    sub, note = df, None
    if vhits:
        mask = pd.Series(True, index=df.index)
        for c, vals in vhits.items():
            mask &= df[c].astype(str).isin(vals)
        sub = df[mask]
        note = 'Filtered to ' + ' and '.join(f'{c} = {", ".join(v)}' for c, v in vhits.items())
    mt = re.search(r'\b(top|bottom|best|worst|first|last)\s+(\d+)\b', q) or re.search(r'\b(\d+)\s+(best|worst|top|bottom)\b', q)
    n = 5
    if mt:
        n = int([g for g in mt.groups() if g.isdigit()][0])
    asc = bool(re.search(r'\b(lowest|minimum|worst|least|smallest|bottom|fewest|weakest)\b', q)) and not I['high']
    explicit = bool(I['high'] or I['low'] or mt)
    gcands = [c for c in ccols if c not in vhits]
    g = gcands[0] if gcands else None
    by_phrase = bool(re.search(r'\b(by|per|each|across|wise|group)\b', q))

    if g is None and not vhits and cats and (explicit or I['share']) and not (I['avg'] and not by_phrase and not re.search(r'\b(which|who|what)\b', q)):
        if re.search(r'\b(which|who|what|top|bottom|rank)\b', q) or I['share']:
            g = cats[0]
            note = f'Grouped by {g}. Name another column (e.g. "by {cats[1]}") to change it.' if len(cats) > 1 else f'Grouped by {g}.'
    if g is not None and len(sub):
        ans = _grouped_answer(sub, g, m, how, n, asc, explicit, note)
        if ans:
            return ans, True
    if vhits and len(sub):
        return _subset_answer(df, sub, vhits, m if (mcols or I['total'] or I['avg'] or not I['count']) else None, how, P), True
    if I['count'] and ccols:
        c = ccols[0]
        u = df[c].dropna().astype(str).unique()
        return f'There are **{len(u):,} unique {c}** values' + (': ' + ', '.join(u[:12]) + ('...' if len(u) > 12 else '') if len(u) <= 30 else '') + '.', True

    # 8) advice / overall summary
    if I['reco']:
        return _advice(df, P, m), True
    if I['summary']:
        body = '\n'.join(f'- {f}' for f in _findings(df, 10))
        return f'**Quick analysis**\n{body}\n\nYou can follow up with: ' + ' | '.join(_suggest_questions(df, P)[:3]), True

    # 9) single column description
    if len(allc) == 1 and not (I['total'] or I['avg'] or I['high'] or I['low'] or I['median']):
        return _describe_column(df, allc[0], P), True

    # 10) metric statistics
    if m and (mcols or I['total'] or I['avg'] or I['median'] or I['high'] or I['low']):
        s = df[m].dropna()
        if not len(s):
            return f'{m} has no values.', True
        if I['high'] or I['low']:
            idx = s.idxmin() if (I['low'] and not I['high']) else s.idxmax()
            row = df.loc[idx]
            detail = ', '.join(f'{c}: {row[c]}' for c in (cats + dates)[:3] if pd.notna(row[c]))
            return f'The {"lowest" if (I["low"] and not I["high"]) else "highest"} {m} is **{_fmt(row[m])}**' + (f' ({detail})' if detail else '') + '.', True
        return (f'**{m}**: total {_fmt(s.sum())}, average {_fmt(s.mean())}, median {_fmt(s.median())}, '
                f'min {_fmt(s.min())}, max {_fmt(s.max())} across {len(s):,} values.'), True

    return ('I could not map that to the data yet. I can rank and compare groups, filter by values, show trends, '
            'correlations, outliers, quality and recommendations. Try: ' + ' | '.join(_suggest_questions(df, P))), False


def ask_local_question(question, df, numeric=None, categorical=None):
    return local_answer(question, df, st.session_state.get('chat_history', []))[0]


# ----------------------------------------------------------------------------
# LLM layer (Gemini / Ollama) with a rich, grounded brief
# ----------------------------------------------------------------------------
# Change this one line to switch Gemini model (e.g. 'gemini-3.5-flash-lite' for cheaper/faster).
GEMINI_MODEL = 'gemini-3.8-flash'

_SYSTEM = (
    "You are Voxora, a senior business data analyst chatting with a non-technical user.\n"
    "RULES:\n"
    "1. Use ONLY the DATA BRIEF and VERIFIED RESULT. Never invent numbers, columns or facts. "
    "If the data cannot answer, say what is missing and what could be asked instead.\n"
    "2. If a VERIFIED RESULT is given, its numbers are computed by Python on the full dataset. Trust them over your own arithmetic.\n"
    "3. Start with the direct answer in one sentence with the key number. Then 2-4 short supporting points. "
    "Then, when useful, one practical 'So what' or next step.\n"
    "4. Compare (vs average, vs next best, % share) instead of quoting lone numbers. Mention correlation is not causation when relevant.\n"
    "5. Be concise and friendly. Use light markdown (bold, short bullets). No long preambles.\n"
    "6. Reply in the same language and script as the user's question (Hindi, Hinglish, Tamil, etc.). Keep column names and numbers unchanged.\n"
    "7. Use the conversation history to resolve follow-ups like 'and for South?' or 'why?'."
)


def _context_pack(df, findings):
    P = _profile(df)
    m = _default_metric(P['numeric'])
    L = [f'Rows: {len(df):,} | Columns: {len(df.columns)} | Missing cells: {int(df.isna().sum().sum())} | Duplicate rows: {int(df.duplicated().sum())}',
         f'Main metric (auto-detected): {m}', '', 'COLUMNS:']
    for c in list(df.columns)[:60]:
        s = df[c]
        nn, u = int(s.notna().sum()), int(s.nunique(dropna=True))
        if c in P['all_numeric'] and nn:
            d = s.describe()
            desc = f'numeric sum={_fmt(s.sum())} mean={_fmt(d["mean"])} median={_fmt(s.median())} min={_fmt(d["min"])} max={_fmt(d["max"])}'
        elif c in P['dates']:
            dt = _to_dt(s).dropna()
            desc = f'date {dt.min():%Y-%m-%d} to {dt.max():%Y-%m-%d}' if len(dt) else 'date'
        else:
            top = s.dropna().astype(str).value_counts().head(5)
            desc = 'top values: ' + ', '.join(f'{k} ({v})' for k, v in top.items())
        L.append(f'- {c} | non-null={nn} unique={u} | {desc}')
    if m:
        for g in P['cats'][:4]:
            t = df.groupby(g, observed=True)[m].agg(['sum', 'mean', 'count']).sort_values('sum', ascending=False).head(12).round(2)
            L += ['', f'{m} BY {g} (sum, mean, count):', t.to_csv()]
        for g1 in P['cats'][:1]:
            for g2 in P['cats'][1:2]:
                try:
                    pv = df.pivot_table(index=g1, columns=g2, values=m, aggfunc='sum').round(1).head(12)
                    L += ['', f'{m} sum, {g1} x {g2}:', pv.to_csv()]
                except Exception:
                    pass
        if P['dates']:
            s, freq, unit = _time_series(df, P['dates'][0], m)
            if s is not None and len(s):
                L += ['', f'{m} per {unit}:', '\n'.join(f'{_plabel(i, freq)}: {_fmt(v)}' for i, v in s.tail(36).items())]
    pairs = _corr_pairs(df, P['numeric'])[:8]
    if pairs:
        L += ['', 'TOP CORRELATIONS:'] + [f'{a} ~ {b}: {r:.2f}' for a, b, r in pairs]
    L += ['', 'KEY FINDINGS:'] + [f'- {f}' for f in findings[:12]]
    L += ['', 'DATA (all rows)' if len(df) <= 80 else 'SAMPLE ROWS (first 10):', df.head(80 if len(df) <= 80 else 10).to_csv(index=False)]
    return '\n'.join(L)[:16000]


def _clean_history(question):
    h = []
    for it in st.session_state.get('chat_history', []):
        c = re.split(r'\n\n_Answer source:', str(it.get('content', '')))[0].strip()
        if c:
            h.append({'role': it.get('role', 'user'), 'content': c})
    if h and h[-1]['role'] == 'user' and h[-1]['content'].strip() == question.strip():
        h = h[:-1]
    return h[-8:]


def _to_english(text):
    try:
        from deep_translator import GoogleTranslator
        return GoogleTranslator(source='auto', target='en').translate(text) or text
    except Exception:
        return text


def _localize(answer, question):
    code = _script_lang(question)
    if not code or len(answer) > 4500:
        return answer
    try:
        from deep_translator import GoogleTranslator
        return GoogleTranslator(source='en', target=code).translate(answer) or answer
    except Exception:
        return answer


def ai_answer(question, df, insights, gemini_key, ollama_url, ollama_model):
    hist = _clean_history(question)
    q_en = _to_english(question) if _script_lang(question) else question
    try:
        local, matched = local_answer(q_en, df, hist)
    except Exception:
        local, matched = '', False
    try:
        brief = _context_pack(df, list(insights) if insights else _findings(df))
    except Exception:
        brief = f'Columns: {list(df.columns)}\nSample:\n{df.head(8).to_csv(index=False)}'

    hist_txt = '\n'.join(f"{h['role'].upper()}: {h['content'][:600]}" for h in hist) or '(no earlier messages)'
    verified = f'\nVERIFIED RESULT (computed by Python on the full dataset):\n{local}\n' if matched and local else ''
    user_prompt = (f'DATA BRIEF:\n{brief}\n\nCONVERSATION SO FAR:\n{hist_txt}\n{verified}\n'
                   f'USER QUESTION: {question}\n\nAnswer now following the rules.')
    tag = ' + verified analytics' if matched else ''

    if gemini_key:
        try:
            from google import genai
            client = genai.Client(api_key=gemini_key)
            try:
                from google.genai import types
                cfg = types.GenerateContentConfig(system_instruction=_SYSTEM, max_output_tokens=2048)
                r = client.models.generate_content(model=GEMINI_MODEL, contents=user_prompt, config=cfg)
            except Exception:
                r = client.models.generate_content(model=GEMINI_MODEL, contents=_SYSTEM + '\n\n' + user_prompt)
            if r.text and r.text.strip():
                return r.text.strip(), 'Gemini' + tag
        except Exception:
            pass
    if ollama_url and ollama_url.strip():
        base = ollama_url.rstrip('/')
        try:
            r = requests.post(base + '/api/chat', json={
                'model': ollama_model, 'stream': False,
                'options': {'temperature': 0.2, 'num_ctx': 8192},
                'messages': [{'role': 'system', 'content': _SYSTEM}, {'role': 'user', 'content': user_prompt}]}, timeout=120)
            r.raise_for_status()
            ans = r.json().get('message', {}).get('content', '').strip()
            if ans:
                return ans, 'Ollama (local)' + tag
        except Exception:
            try:
                r = requests.post(base + '/api/generate', json={'model': ollama_model, 'prompt': _SYSTEM + '\n\n' + user_prompt,
                                                                'stream': False, 'options': {'temperature': 0.2}}, timeout=120)
                r.raise_for_status()
                ans = r.json().get('response', '').strip()
                if ans:
                    return ans, 'Ollama (local)' + tag
            except Exception:
                pass
    return _localize(local or 'I could not analyse that question.', question), 'Built-in Python analytics'


# ----------------------------------------------------------------------------
# Smarter voice narration (spoken-style briefing instead of reading raw insights)
# ----------------------------------------------------------------------------
def _spk_num(x):
    """Say numbers the way people talk (Indian system: thousand, lakh, crore)."""
    try:
        x = float(x)
    except Exception:
        return str(x)
    a, sign = abs(x), ('minus ' if x < 0 else '')
    if a >= 1e7:
        v, u = a / 1e7, ' crore'
    elif a >= 1e5:
        v, u = a / 1e5, ' lakh'
    elif a >= 1e3:
        v, u = a / 1e3, ' thousand'
    else:
        v, u = a, ''
    s = (f'{v:.2f}' if not u else f'{v:.1f}').rstrip('0').rstrip('.')
    return sign + (s or '0') + u


def _spk_name(c):
    return re.sub(r'\s+', ' ', re.sub(r'[_\-]+', ' ', str(c))).strip()


def _spk_period(ts, freq):
    if freq == 'QS':
        return f'quarter {ts.quarter} of {ts.year}'
    if freq == 'MS':
        return ts.strftime('%B %Y')
    return ts.strftime('%d %B %Y').lstrip('0')


def make_narration(df, insights=None):
    """Build a short, natural, speech-friendly briefing (numbers humanised, no symbols)."""
    try:
        P = _profile(df)
        m = _default_metric(P['numeric'])
        mn = _spk_name(m) if m else None
        avg_type = bool(m) and any(t in str(m).lower() for t in ('price', 'rate', 'age', 'score', 'ratio', 'percent', 'margin', 'rating'))
        how = 'mean' if avg_type else 'sum'
        body = []
        n = len(df)
        body.append(f"Here is your data briefing. Your file has {_spk_num(n) if n >= 1000 else n} rows and {len(df.columns)} columns.")
        if m:
            s = df[m].dropna()
            if len(s):
                if avg_type:
                    body.append(f"The average {mn} is {_spk_num(s.mean())}, ranging from {_spk_num(s.min())} to {_spk_num(s.max())}.")
                else:
                    body.append(f"The total {mn} is {_spk_num(s.sum())}, an average of {_spk_num(s.mean())} per record. "
                                f"The highest single value is {_spk_num(s.max())} and the lowest is {_spk_num(s.min())}.")
        for g in P['cats'][:2]:
            gn = _spk_name(g)
            if m:
                grp = df.dropna(subset=[g]).groupby(g, observed=True)[m].agg(how).dropna().sort_values(ascending=False)
            else:
                grp = df[g].dropna().astype(str).value_counts()
            if len(grp) > 1:
                share = ''
                if how == 'sum' and grp.sum() > 0 and bool((grp >= 0).all()):
                    share = f", with {grp.iloc[0] / grp.sum() * 100:.0f} percent of the total"
                body.append(f"By {gn}, {_spk_name(grp.index[0])} is the leader{share}, while {_spk_name(grp.index[-1])} is the weakest.")
        if m and P['dates']:
            s, freq, unit = _time_series(df, P['dates'][0], m)
            if s is not None and len(s) >= 3:
                _, _, d = _trend_stats(s)
                ch = _chg(s.iloc[0], s.iloc[-1])
                if d == 'broadly flat':
                    t = f"Over time, {mn} stays fairly steady"
                else:
                    t = f"Over time, {mn} is trending {d}"
                if ch is not None:
                    t += f", {'up' if ch >= 0 else 'down'} {abs(ch):.0f} percent from {_spk_period(s.index[0], freq)} to {_spk_period(s.index[-1], freq)}"
                body.append(t + f". The strongest {unit} was {_spk_period(s.idxmax(), freq)}.")
        pairs = _corr_pairs(df, P['numeric'])
        if pairs and abs(pairs[0][2]) >= 0.6:
            a, b, r = pairs[0]
            body.append(f"{_spk_name(a)} and {_spk_name(b)} move closely {'together' if r > 0 else 'in opposite directions'}, "
                        f"so changes in one often go with changes in the other.")
        if m:
            o = _outliers(df[m])
            if o is not None and len(o):
                body.append(f"I also spotted {len(o)} unusual {mn} values that are worth checking.")
        miss, dup = int(df.isna().sum().sum()), int(df.duplicated().sum())
        if miss or dup:
            parts = []
            if miss:
                parts.append(f"{_spk_num(miss) if miss >= 1000 else miss} missing cells")
            if dup:
                parts.append(f"{_spk_num(dup) if dup >= 1000 else dup} duplicate rows")
            quality = "Heads up, the data has " + " and ".join(parts) + ", so clean it before relying on exact figures."
        else:
            quality = "Data quality looks clean, with no missing values or duplicates."
        ask = f"which {_spk_name(P['cats'][0])} performs best" if P['cats'] else "what drives the numbers"
        closing = f"That is the summary. Open the Ask Your Data tab and ask me anything, for example, {ask}."
        out, budget = [], 1500
        for sent in body + [quality]:
            if sum(len(x) + 1 for x in out) + len(sent) + len(closing) <= budget or len(out) < 2:
                out.append(sent)
        out.append(closing)
        return ' '.join(out)
    except Exception:
        return ' '.join(insights) if insights else 'Your analysis is ready.'


# ----------------------------------------------------------------------------
# Multilingual neural voice engine (Microsoft Edge neural voices, gTTS fallback)
# ----------------------------------------------------------------------------
_VOICE_CACHE = {}


def _run_async(make_coro, timeout=60):
    """Run an async call safely from Streamlit (own thread + own event loop)."""
    import asyncio
    import threading
    res = {}

    def target():
        try:
            res['v'] = asyncio.run(make_coro())
        except Exception as e:  # noqa
            res['e'] = e
    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError('The speech service timed out.')
    if 'e' in res:
        raise res['e']
    return res['v']


def _pick_voice(voices, lang):
    """Choose the best neural voice for a language code (prefers India locale, female voice)."""
    cands = [v for v in voices if str(v.get('Locale', '')).lower().split('-')[0] == lang]
    if not cands:
        return None

    def score(v):
        loc = str(v.get('Locale', '')).lower()
        return (0 if loc == f'{lang}-in' else 1, 0 if v.get('Gender') == 'Female' else 1, v.get('ShortName', ''))
    return sorted(cands, key=score)[0]['ShortName']


def synthesize_speech(text, lang_code):
    """Return (mp3_bytes, engine_label). Tries neural voices first, then gTTS."""
    errors = []
    try:
        import edge_tts
        if 'voices' not in _VOICE_CACHE:
            _VOICE_CACHE['voices'] = _run_async(lambda: edge_tts.list_voices(), timeout=30)
        voice = _pick_voice(_VOICE_CACHE['voices'], lang_code)
        if voice:
            async def _go():
                comm = edge_tts.Communicate(text, voice, rate='-3%')
                buf = bytearray()
                async for chunk in comm.stream():
                    if chunk.get('type') == 'audio':
                        buf.extend(chunk['data'])
                return bytes(buf)
            audio = _run_async(_go, timeout=90)
            if len(audio) >= 1000:
                return audio, f'Neural voice ({voice})'
            errors.append('neural voice returned too little audio')
        else:
            errors.append(f'no neural voice for {lang_code}')
    except Exception as e:
        errors.append(f'neural voice: {e}')
    try:
        import io as _io
        from gtts import gTTS
        buf = _io.BytesIO()
        gTTS(text=text, lang=lang_code, slow=False).write_to_fp(buf)
        return buf.getvalue(), 'gTTS (fallback)'
    except Exception as e:
        errors.append(f'gTTS: {e}')
    raise RuntimeError('No voice engine worked. ' + ' | '.join(errors))


# ----------------------------------------------------------------------------
# Reliable narration translation (retries, fallbacks, never caches failures)
# ----------------------------------------------------------------------------
_TR_CACHE = {}


def _chunk_text(text, limit=450):
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks, cur = [], ''
    for p in parts:
        if len(cur) + len(p) + 1 <= limit:
            cur = (cur + ' ' + p).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


def _tr_google(text, code):
    import time
    from deep_translator import GoogleTranslator
    last = None
    for wait in (0, 2, 5, 10):          # back off when Google throttles the IP
        if wait:
            time.sleep(wait)
        try:
            out = GoogleTranslator(source='auto', target=code).translate(text)
            if out:
                return out
        except Exception as e:
            last = e
            if 'many requests' not in str(e).lower() and '429' not in str(e):
                break
    raise RuntimeError(f'Google Translate: {last}')


def _tr_mymemory(text, code):
    import time
    from deep_translator import MyMemoryTranslator
    out = []
    for ch in _chunk_text(text, 450):
        out.append(MyMemoryTranslator(source='en-GB', target=f'{code}-IN').translate(ch))
        time.sleep(0.3)
    return ' '.join(o for o in out if o)


def _tr_libre(text, code, url, key):
    payload = {'q': text, 'source': 'auto', 'target': code, 'format': 'text'}
    if key:
        payload['api_key'] = key
    r = requests.post(url, json=payload, timeout=30)
    r.raise_for_status()
    return r.json().get('translatedText')


def narration_translate(text, target_language, provider, libre_url, libre_key, languages=None):
    """Same return contract as translate_text: (text, engine). Failures are never cached."""
    languages = languages or {"English": "en", "Hindi": "hi", "Bengali": "bn", "Tamil": "ta", "Telugu": "te",
                              "Marathi": "mr", "Gujarati": "gu", "Kannada": "kn", "Malayalam": "ml", "Punjabi": "pa"}
    if target_language == 'English' or provider == 'Off':
        return text, ('No translation needed' if target_language == 'English' else 'Translation disabled')
    code = languages[target_language]
    key = (text, code, provider)
    if key in _TR_CACHE:
        return _TR_CACHE[key]
    if provider.startswith('Automatic'):
        order = ['Google Translate', 'MyMemory', 'LibreTranslate']
    elif provider == 'Google Translate':
        order = ['Google Translate', 'MyMemory']
    else:
        order = [provider, 'Google Translate', 'MyMemory']
    errors = []
    for name in order:
        try:
            if name == 'Google Translate':
                res = _tr_google(text, code)
            elif name == 'MyMemory':
                res = _tr_mymemory(text, code)
            else:
                if not libre_url:
                    continue
                res = _tr_libre(text, code, libre_url, libre_key)
            if res and res.strip() and res.strip() != text.strip():
                _TR_CACHE[key] = (res, name)
                return res, name
        except Exception as e:
            errors.append(f'{name}: {str(e)[:120]}')
    return text, 'Translation unavailable. Showing original English text. ' + ' | '.join(errors)