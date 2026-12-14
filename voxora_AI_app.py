import io
import base64
import requests
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st
from gtts import gTTS

st.set_page_config(page_title="Voxora AI", page_icon="📊", layout="wide")
LANGUAGES = {"English":"en", "Hindi":"hi", "Bengali":"bn", "Tamil":"ta", "Telugu":"te", "Marathi":"mr", "Gujarati":"gu", "Kannada":"kn", "Malayalam":"ml", "Punjabi":"pa"}

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}
.block-container {
    padding-top: 1.35rem;
    padding-bottom: 2.5rem;
    max-width: 1400px;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0d16 0%, #131322 100%);
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}
section[data-testid="stSidebar"] * {
    color: #e2e8f0;
}
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    border-color: rgba(255, 255, 255, 0.22) !important;
    color: #0f172a !important;
}
section[data-testid="stSidebar"] div[data-baseweb="select"] span,
section[data-testid="stSidebar"] div[data-baseweb="select"] svg {
    color: #0f172a !important;
    fill: #0f172a !important;
}
section[data-testid="stSidebar"] input::placeholder {
    color: #64748b !important;
}
.hero {
    position: relative;
    padding: 1.65rem 2rem;
    border-radius: 20px;
    background: radial-gradient(circle at 88% 20%, rgba(56, 189, 248, 0.28), transparent 45%),
                linear-gradient(125deg, #0f172a 0%, #1e3a8a 55%, #0284c7 100%);
    color: white;
    margin-bottom: 1.15rem;
    box-shadow: 0 14px 32px -12px rgba(15, 23, 42, 0.35);
    border: 1px solid rgba(255, 255, 255, 0.14);
}
.hero-badge {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.22);
    color: #e0f2fe;
    padding: 0.24rem 0.65rem;
    border-radius: 999px;
    margin-bottom: 0.65rem;
}
.hero h1 {
    color: #ffffff;
    font-weight: 800;
    font-size: 2rem;
    letter-spacing: -0.02em;
    margin: 0;
}
.hero p {
    color: #dbeafe;
    font-size: 1rem;
    font-weight: 500;
    margin: 0.4rem 0 0;
}
.sub-banner {
    color: #475569;
    font-size: 0.95rem;
    margin-bottom: 1rem;
}
div[data-testid="stFileUploader"] section {
    background: #ffffff;
    border: 1.5px dashed #93c5fd;
    border-radius: 16px;
    padding: 1.15rem 1.25rem;
    transition: all 0.2s ease;
}
div[data-testid="stFileUploader"] section:hover {
    border-color: #2563eb;
    background: #f8fbff;
}
.sample-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 1.2rem 1.35rem;
    margin-top: 0.75rem;
    box-shadow: 0 4px 16px -6px rgba(15, 23, 42, 0.08);
}
.sample-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.65rem;
}
.sample-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #0f172a;
    margin: 0;
}
.sample-pill {
    font-size: 0.75rem;
    font-weight: 600;
    color: #0369a1;
    background: #e0f2fe;
    padding: 0.22rem 0.6rem;
    border-radius: 999px;
}

/* Front-page cosmic assistant styling */
.landing-title-wrap {
    text-align: center;
    margin-top: 0.75rem;
    margin-bottom: 1.4rem;
}
.landing-kicker {
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 0.34em;
    text-transform: uppercase;
    color: #f8fafc;
    margin-bottom: 0.55rem;
}
.landing-sub {
    font-size: 1.02rem;
    font-weight: 400;
    color: #cbd5e1;
    margin: 0;
}
.glass-shell-marker {
    display: none;
}
div[data-testid="stVerticalBlock"]:has(> div [data-testid="stMarkdown"] .glass-shell-marker) {
    max-width: 860px;
    margin: 0 auto 1.6rem auto;
    padding: 1.5rem 1.75rem 1.75rem 1.75rem;
    border-radius: 26px;
    background:
        radial-gradient(circle at 50% 24%, rgba(124, 58, 237, 0.34), transparent 58%),
        linear-gradient(180deg, rgba(30, 27, 46, 0.86) 0%, rgba(19, 19, 32, 0.92) 100%);
    border: 1px solid rgba(255, 255, 255, 0.16);
    box-shadow:
        0 28px 65px -18px rgba(0, 0, 0, 0.75),
        inset 0 1px 0 rgba(255, 255, 255, 0.14);
    backdrop-filter: blur(18px);
}
.glass-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 1.15rem;
}
.glass-brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
}
.glass-avatar {
    width: 38px;
    height: 38px;
    border-radius: 50%;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.18);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #ffffff;
    font-size: 1.05rem;
}
.glass-brand-name {
    font-size: 0.96rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.2;
}
.glass-brand-meta {
    font-size: 0.74rem;
    color: #94a3b8;
}
.glass-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.32rem 0.8rem;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.16);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #e2e8f0;
}
.glass-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #34d399;
    box-shadow: 0 0 8px #34d399;
}

/* File uploader styled like the pill bar inside the glass card */
div[data-testid="stVerticalBlock"]:has(> div [data-testid="stMarkdown"] .glass-shell-marker) div[data-testid="stFileUploader"] label {
    display: none;
}
div[data-testid="stVerticalBlock"]:has(> div [data-testid="stMarkdown"] .glass-shell-marker) div[data-testid="stFileUploader"] section {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 18px;
    padding: 0.85rem 1.15rem;
    color: #f8fafc;
    transition: all 0.2s ease;
}
div[data-testid="stVerticalBlock"]:has(> div [data-testid="stMarkdown"] .glass-shell-marker) div[data-testid="stFileUploader"] section:hover {
    background: rgba(255, 255, 255, 0.1);
    border-color: rgba(167, 139, 250, 0.65);
}
div[data-testid="stVerticalBlock"]:has(> div [data-testid="stMarkdown"] .glass-shell-marker) div[data-testid="stFileUploader"] section * {
    color: #e2e8f0;
}
div[data-testid="stVerticalBlock"]:has(> div [data-testid="stMarkdown"] .glass-shell-marker) div[data-testid="stFileUploader"] button,
div[data-testid="stVerticalBlock"]:has(> div [data-testid="stMarkdown"] .glass-shell-marker) div[data-testid="stFileUploader"] button * {
    background-color: #ffffff !important;
    color: #0f172a !important;
    fill: #0f172a !important;
    border: none !important;
    border-radius: 999px !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}
div[data-testid="stVerticalBlock"]:has(> div [data-testid="stMarkdown"] .glass-shell-marker) div[data-testid="stFileUploader"] button {
    padding: 0.35rem 1rem !important;
}

.quick-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #94a3b8;
    margin: 1rem 0 0.65rem 0.15rem;
}
.quick-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.75rem;
}
@media (max-width: 768px) {
    .quick-grid {
        grid-template-columns: repeat(2, 1fr);
    }
}
.quick-tile {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.75rem 0.85rem;
    border-radius: 16px;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.13);
    transition: all 0.18s ease;
}
.quick-tile:hover {
    background: rgba(255, 255, 255, 0.11);
    border-color: rgba(255, 255, 255, 0.26);
    transform: translateY(-2px);
}
.quick-icon {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.95rem;
    color: #ffffff;
    flex-shrink: 0;
}
.quick-title {
    font-size: 0.84rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.2;
}
.quick-desc {
    font-size: 0.7rem;
    color: #94a3b8;
    margin-top: 0.12rem;
}

/* Compact header once file is uploaded */
.hero-compact {
    padding: 1.15rem 1.5rem;
    border-radius: 16px;
    background: linear-gradient(125deg, #131126 0%, #241b4b 55%, #1e3a8a 100%);
    color: white;
    margin-bottom: 1rem;
    border: 1px solid rgba(255, 255, 255, 0.14);
}
.hero-compact h2 {
    color: #ffffff;
    margin: 0;
    font-size: 1.45rem;
    font-weight: 800;
}
.hero-compact p {
    color: #cbd5e1;
    margin: 0.25rem 0 0;
    font-size: 0.88rem;
}
</style>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Settings")
    language = st.selectbox("Explanation language", list(LANGUAGES))
    st.divider()
    st.subheader("AI providers (optional)")
    gemini_key = st.text_input("Gemini API key", type="password", help="Optional cloud AI for richer explanations.")
    ollama_url = st.text_input("Ollama URL", value="http://localhost:11434", help="Optional local AI. Install/run Ollama and download a model first.")
    ollama_model = st.text_input("Ollama model", value="qwen2.5:3b")
    st.caption("Gemini and Ollama are optional. Core calculations and supported Q&A work without either.")
    st.divider()
    st.subheader("Translation provider")
    translation_provider = st.selectbox("Translation", ["Automatic (Google Translate → LibreTranslate)", "Google Translate", "LibreTranslate", "Off"])
    libre_url = st.text_input("LibreTranslate server (optional)", value="https://libretranslate.com/translate")
    libre_key = st.text_input("LibreTranslate API key (if required)", type="password")
    st.caption("Translation services need internet or a reachable self-hosted server. Availability and language coverage vary.")

def read_file(file):
    if file.name.lower().endswith('.csv'):
        try: return pd.read_csv(file)
        except UnicodeDecodeError:
            file.seek(0); return pd.read_csv(file, encoding='latin-1')
    return pd.read_excel(file)

def clean_frame(df):
    df=df.copy(); df.columns=[str(c).strip() for c in df.columns]
    for c in df.columns:
        if df[c].dtype=='object':
            converted=pd.to_numeric(df[c].astype(str).str.replace(',','',regex=False).str.replace('₹','',regex=False).str.replace('$','',regex=False),errors='coerce')
            if converted.notna().mean()>.8: df[c]=converted
    return df

def profile_data(df):
    """Classify only columns that genuinely exist and are usable in charts.

    Numeric columns are inferred from their values. Date-like columns are kept
    separate, and high-cardinality text/ID fields are not mislabelled as
    categories just because their dtype is object.
    """
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    date_columns = []
    categorical = []
    for col in df.columns:
        if col in numeric:
            continue
        series = df[col].dropna()
        if series.empty:
            continue
        name = str(col).strip().lower()
        parsed_dates = pd.to_datetime(series, errors='coerce')
        date_ratio = float(parsed_dates.notna().mean()) if len(parsed_dates) else 0.0
        looks_like_date = any(token in name for token in ('date', 'datetime', 'timestamp'))
        if date_ratio >= 0.85 and (looks_like_date or pd.api.types.is_datetime64_any_dtype(df[col])):
            date_columns.append(col)
            continue
        # A category must be a real source column with repeated, meaningful values.
        unique_count = int(series.nunique(dropna=True))
        if (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])
                or pd.api.types.is_bool_dtype(df[col]) or isinstance(df[col].dtype, pd.CategoricalDtype)):
            max_categories = min(50, max(10, int(len(df) * 0.5)))
            if 1 < unique_count <= max_categories:
                categorical.append(col)
    return numeric, categorical, int(df.isna().sum().sum()), int(df.duplicated().sum())

def choose_metric(numeric):
    for term in ['revenue','sales','amount','profit','price','cost','quantity','total']:
        for col in numeric:
            if term in col.lower(): return col
    return numeric[0] if numeric else None

def make_insights(df,numeric,categorical):
    out=[]; metric=choose_metric(numeric)
    out.append(f"The dataset contains {len(df):,} rows and {len(df.columns)} columns.")
    if metric:
        s=df[metric].dropna()
        if len(s):
            out += [f"{metric} totals {s.sum():,.2f}, with an average of {s.mean():,.2f}.",f"The highest {metric} value is {s.max():,.2f}; the lowest is {s.min():,.2f}."]
            if len(s)>1: out.append(f"The standard deviation for {metric} is {s.std():,.2f}.")
    for col in categorical[:3]:
        counts=df[col].astype(str).value_counts()
        if len(counts):
            out.append(f"The most frequent {col} is {counts.index[0]} ({counts.iloc[0]} records).")
            if metric:
                grouped=df.groupby(col,dropna=True)[metric].sum().sort_values(ascending=False)
                if len(grouped): out.append(f"By total {metric}, {grouped.index[0]} is the leading {col} group ({grouped.iloc[0]:,.2f}).")
    if df.isna().sum().sum(): out.append(f"There are {int(df.isna().sum().sum()):,} missing cells.")
    if df.duplicated().sum(): out.append(f"There are {int(df.duplicated().sum()):,} duplicate rows.")
    return out

def ask_local_question(question,df,numeric,categorical):
    q=question.lower(); metric=choose_metric(numeric)
    if any(w in q for w in ['row','record',' कितने','कितनी']): return f"The dataset has {len(df):,} rows and {len(df.columns)} columns."
    if any(w in q for w in ['column','field']): return "The columns are: "+", ".join(map(str,df.columns))+"."
    if any(w in q for w in ['missing','null','blank']): return f"There are {int(df.isna().sum().sum()):,} missing cells."
    if any(w in q for w in ['duplicate','repeated']): return f"There are {int(df.duplicated().sum()):,} duplicate rows."
    if metric and any(w in q for w in ['total','sum','revenue','sales','profit','amount']): return f"The total of {metric} is {df[metric].sum(skipna=True):,.2f}; the average is {df[metric].mean(skipna=True):,.2f}."
    if metric and any(w in q for w in ['average','mean','avg']): return f"The average {metric} is {df[metric].mean(skipna=True):,.2f}."
    if metric and any(w in q for w in ['highest','maximum','max','best','top']):
        row=df.loc[df[metric].idxmax()]; detail=', '.join(f"{c}: {row[c]}" for c in categorical[:2]); return f"The highest {metric} is {row[metric]:,.2f}. "+detail
    if metric and any(w in q for w in ['lowest','minimum','min','worst']):
        row=df.loc[df[metric].idxmin()]; detail=', '.join(f"{c}: {row[c]}" for c in categorical[:2]); return f"The lowest {metric} is {row[metric]:,.2f}. "+detail
    for col in categorical:
        if col.lower() in q or any(str(v).lower() in q for v in df[col].dropna().astype(str).unique()[:100]):
            if metric:
                g=df.groupby(col,dropna=True)[metric].sum().sort_values(ascending=False)
                if len(g): return f"Grouped by {col}, highest total {metric}: {g.index[0]} ({g.iloc[0]:,.2f}); lowest: {g.index[-1]} ({g.iloc[-1]:,.2f})."
    return "I can answer questions about totals, averages, highest/lowest values, columns, missing values, duplicates and category comparisons."

def ai_answer(question,df,insights,gemini_key,ollama_url,ollama_model):
    prompt=f"You are a careful business data analyst. Use only this dataset summary and sample; never invent numbers. Dataset shape: {df.shape}. Columns: {list(df.columns)}. Insights: {insights}. Sample: {df.head(8).to_csv(index=False)}. Question: {question}. Give a concise answer."
    if gemini_key:
        try:
            from google import genai
            client=genai.Client(api_key=gemini_key)
            r=client.models.generate_content(model='gemini-2.5-flash',contents=prompt)
            if r.text: return r.text, 'Gemini'
        except Exception: pass
    if ollama_url.strip():
        try:
            r=requests.post(ollama_url.rstrip('/')+'/api/generate',json={'model':ollama_model,'prompt':prompt,'stream':False},timeout=90)
            r.raise_for_status(); answer=r.json().get('response','').strip()
            if answer: return answer, 'Ollama (local)'
        except Exception: pass
    return ask_local_question(question,df,*profile_data(df)[:2]), 'Built-in Python analytics'

# ---- Smarter chat & insight engine (overrides the three functions above) ----
from voxanalytics_brain import make_insights, ask_local_question, ai_answer, make_narration, synthesize_speech, narration_translate

@st.cache_data(show_spinner=False, ttl=3600)
def translate_text(text,target_language,provider,libre_url,libre_key):
    if target_language=='English' or provider=='Off': return text, ('No translation needed' if target_language=='English' else 'Translation disabled')
    errors=[]
    choices=['Google Translate','LibreTranslate'] if provider.startswith('Automatic') else [provider]
    for choice in choices:
        try:
            if choice=='Google Translate':
                from deep_translator import GoogleTranslator
                result=GoogleTranslator(source='auto',target=LANGUAGES[target_language]).translate(text)
            else:
                payload={'q':text,'source':'auto','target':LANGUAGES[target_language],'format':'text'}
                if libre_key: payload['api_key']=libre_key
                response=requests.post(libre_url,json=payload,timeout=30); response.raise_for_status()
                result=response.json().get('translatedText')
            if result: return result, choice
        except Exception as e: errors.append(f'{choice}: {e}')
    return text, 'Translation unavailable. Showing original English text. '+ ' | '.join(errors)

if 'uploaded_data' not in st.session_state:
    st.session_state.uploaded_data = None

uploaded = None

if st.session_state.uploaded_data is None:
    st.markdown('''
    <style>
    .stApp {
        background:
            radial-gradient(circle at 18% 15%, rgba(88, 28, 135, 0.32), transparent 42%),
            radial-gradient(circle at 85% 80%, rgba(14, 116, 144, 0.25), transparent 45%),
            linear-gradient(145deg, #090910 0%, #0f0e1a 50%, #090c14 100%);
    }
    header[data-testid="stHeader"] {
        display: none !important;
    }
    </style>
    <div class="landing-title-wrap">
        <div class="landing-kicker">VOXORA AI &nbsp;·&nbsp; AI ASSISTANT</div>
        <p class="landing-sub">What can I help you analyze today?</p>
    </div>
    ''', unsafe_allow_html=True)

    glass_box = st.container()
    with glass_box:
        st.markdown('''
        <span class="glass-shell-marker"></span>
        <div class="glass-topbar">
            <div class="glass-brand">
                <div class="glass-avatar">✦</div>
                <div>
                    <div class="glass-brand-name">Voxora AI</div>
                    <div class="glass-brand-meta">Online · Multilingual Data Engine</div>
                </div>
            </div>
            <div class="glass-pill"><span class="glass-dot"></span>EXCEL &amp; CSV READY</div>
        </div>
        ''', unsafe_allow_html=True)

        uploaded = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"], label_visibility="collapsed", key="landing_uploader")

        st.markdown('''
        <div class="quick-label">QUICK CAPABILITIES</div>
        <div class="quick-grid">
            <div class="quick-tile">
                <div class="quick-icon" style="background:linear-gradient(135deg,#ec4899,#db2777);">📊</div>
                <div>
                    <div class="quick-title">Analyze</div>
                    <div class="quick-desc">Data &amp; trends</div>
                </div>
            </div>
            <div class="quick-tile">
                <div class="quick-icon" style="background:linear-gradient(135deg,#8b5cf6,#6d28d9);">✦</div>
                <div>
                    <div class="quick-title">Visualize</div>
                    <div class="quick-desc">Auto KPI &amp; charts</div>
                </div>
            </div>
            <div class="quick-tile">
                <div class="quick-icon" style="background:linear-gradient(135deg,#3b82f6,#1d4ed8);">文A</div>
                <div>
                    <div class="quick-title">Translate</div>
                    <div class="quick-desc">10 Indian languages</div>
                </div>
            </div>
            <div class="quick-tile">
                <div class="quick-icon" style="background:linear-gradient(135deg,#10b981,#059669);">🔊</div>
                <div>
                    <div class="quick-title">Voice Brief</div>
                    <div class="quick-desc">Audio insights</div>
                </div>
            </div>
        </div>
        ''', unsafe_allow_html=True)

    _, mid_col, _ = st.columns([1.2, 3.6, 1.2])
    with mid_col:
        with st.expander("📋 Preview or download sample business Excel/CSV data"):
            sample=pd.DataFrame({'Date':pd.date_range('2026-01-01',periods=8,freq='MS'),'Product':['Jeans','Shirts','Shoes','Jeans','Shirts','Shoes','Jeans','Shirts'],'Region':['North','South','East','West','North','South','East','West'],'Sales':[52000,41000,63000,71000,49000,58000,82000,67000],'Marketing_Spend':[8000,7000,9000,10000,7500,8500,11000,9500],'Leads':[120,95,140,160,110,130,180,155]})
            st.dataframe(sample,use_container_width=True)
            st.download_button('Download sample CSV',sample.to_csv(index=False).encode('utf-8'),'sample_business_data.csv','text/csv')
else:
    top_l, top_r = st.columns([5, 1])
    with top_l:
        st.markdown('<div class="hero-compact"><h2>📊 Voxora AI</h2><p>Your Data. Your Language. Your Intelligence.</p></div>', unsafe_allow_html=True)
    with top_r:
        if st.button("↩ Upload New File", use_container_width=True):
            st.session_state.uploaded_data = None
            st.session_state.pop('voice_audio_key', None)
            st.session_state.pop('chat_history', None)
            st.rerun()

if uploaded is not None:
    st.session_state.uploaded_data = {
        'name': uploaded.name,
        'size': uploaded.size,
        'bytes': uploaded.getvalue(),
    }
    st.rerun()

if st.session_state.uploaded_data is not None:
    try:
        file_buf = io.BytesIO(st.session_state.uploaded_data['bytes'])
        file_buf.name = st.session_state.uploaded_data['name']
        file_size = st.session_state.uploaded_data['size']
        df=clean_frame(read_file(file_buf))
        if df.empty: st.error('The uploaded file has no data rows.'); st.stop()
        numeric,categorical,missing,duplicates=profile_data(df); insights=make_insights(df,numeric,categorical)
        st.success(f"Loaded {file_buf.name} successfully.")

        # Narration is prepared and rendered OUTSIDE the tabs so it is present
        # immediately alongside the dashboard, not hidden in the AI Insights tab.
        st.subheader('🔊 Your analysis is ready — listen while you explore')
        source_text=make_narration(df,insights)
        try:
            audio_key=f"{file_buf.name}:{file_size}:{language}:{translation_provider}:{hash(source_text)}"
            if st.session_state.get('voice_audio_key') != audio_key:
                with st.spinner(f'Preparing {language} voice explanation...'):
                    spoken,engine=narration_translate(source_text,language,translation_provider,libre_url,libre_key,LANGUAGES)
                    # If translation failed the text is still English, so use an English voice
                    # instead of a Bengali/Hindi/etc. voice reading English words.
                    voice_lang=LANGUAGES[language] if spoken!=source_text else 'en'
                    audio_bytes,voice_tts=synthesize_speech(spoken,voice_lang)
                    # A zero-byte/very small response creates the grey 0:00 player
                    # seen in the previous build. Do not cache or display invalid audio.
                    if len(audio_bytes) < 1000:
                        raise RuntimeError(f'The speech service returned an incomplete audio file ({len(audio_bytes)} bytes).')
                    st.session_state.voice_audio=audio_bytes
                    st.session_state.voice_audio_key=audio_key
                    st.session_state.voice_spoken_text=spoken
                    st.session_state.voice_engine=engine
                    st.session_state.voice_tts=voice_tts
            spoken=st.session_state.voice_spoken_text
            engine=st.session_state.voice_engine
            audio_bytes=st.session_state.voice_audio
            st.caption(f'Narration is generated from the same findings shown below. Translation: {engine} · Voice: {st.session_state.get("voice_tts","gTTS")} · Audio: {len(audio_bytes):,} bytes')
            if language != 'English' and spoken == source_text:
                st.warning('Translation was unavailable, so the narration is in the original English text.')
            # Render a real MP3 data URI. This avoids Streamlit's media-file
            # indirection that can leave the native player stuck at 0:00.
            audio_b64=base64.b64encode(audio_bytes).decode('ascii')
            audio_html=f'''<audio controls autoplay preload="auto" style="width:100%;height:48px;" src="data:audio/mpeg;base64,{audio_b64}"></audio>'''
            st.components.v1.html(audio_html, height=58)
            st.caption('If your browser blocks autoplay, press ▶ once. The audio should show a real duration and progress when loaded.')
        except Exception as e:
            st.error(f'Automatic voice generation failed: {e}. Check your internet connection and language support.')
            st.info('The dashboard and written insights are still available. Use the audio player again after fixing the connection.')

        t1,t2,t3,t4=st.tabs(['📊 Dashboard','💡 AI Insights','🎙️ Ask Your Data','🧾 Data Preview'])
        with t1:
            # Dashboard inspired by the supplied Oil & Gas dashboard reference:
            # dark header, vertical KPI rail, and a dense three-column chart grid.
            themes = {
                'Berry': {'accent':'#ef3340','pink':'#e91e63','purple':'#9826ad','blue':'#4054b2','bg':'#eef2f6'},
                'Ocean': {'accent':'#0284c7','pink':'#0ea5e9','purple':'#2563eb','blue':'#1e3a8a','bg':'#edf4f8'},
                'Sunset': {'accent':'#ea580c','pink':'#db2777','purple':'#7c3aed','blue':'#3730a3','bg':'#f6f0ec'},
                'Violet': {'accent':'#7e22ce','pink':'#c026d3','purple':'#5b21b6','blue':'#312e81','bg':'#f2eff8'},
                'Teal': {'accent':'#0d9488','pink':'#0891b2','purple':'#2563eb','blue':'#1e3a8a','bg':'#edf6f4'},
            }
            head_left, head_right = st.columns([4, 1.3])
            with head_left:
                st.markdown('<div class="dash-title">VOXORA EXECUTIVE DASHBOARD</div>', unsafe_allow_html=True)
            with head_right:
                theme_name = st.selectbox('Theme', list(themes), index=0, label_visibility='collapsed', key='dash_theme')
            pal = themes[theme_name]
            st.markdown(f'''<style>
            .dash-title{{background:linear-gradient(120deg,#0f172a,#1e293b);color:#fff;padding:17px 22px;border-radius:14px;font-size:20px;font-weight:800;letter-spacing:.4px;margin-bottom:10px;box-shadow:0 8px 20px -10px rgba(15,23,42,.45);border:1px solid rgba(255,255,255,.1)}}
            .stApp{{background:{pal['bg']}}}
            .kpi-tile{{border-radius:14px;color:white;text-align:center;padding:14px 8px;margin:0 0 11px 0;min-height:94px;box-shadow:0 8px 18px -8px rgba(15,23,42,.35);border:1px solid rgba(255,255,255,.2);transition:transform .15s ease}}
            .kpi-tile:hover{{transform:translateY(-2px)}}
            .kpi-label{{font-size:12px;font-weight:700;letter-spacing:.06em;opacity:.95}} .kpi-value{{font-size:27px;font-weight:800;margin-top:6px}}
            .dash-card-marker{{display:none}}
            div[data-testid="stVerticalBlock"]:has(> div [data-testid="stMarkdown"] .dash-card-marker){{background:#ffffff;border:1px solid #e2e8f0;border-radius:16px;padding:14px 16px 8px 16px;margin-bottom:14px;box-shadow:0 8px 22px -12px rgba(15,23,42,.14);min-height:285px}}
            .dash-card h3{{font-size:17px;font-weight:700;margin:0;color:#0f172a;letter-spacing:-.01em}} .dash-sub{{font-size:12.5px;color:#64748b;margin:3px 0 8px}}
            div[data-testid="stPlotlyChart"]{{background:transparent}}
            </style>''', unsafe_allow_html=True)

            # Every chart below is built from columns that exist in the uploaded
            # file. No fallback columns such as "Record", "Records", "Check"
            # or "Count" are added to the dataset or shown as source fields.
            metric = choose_metric(numeric)
            cat_main = categorical[0] if categorical else None
            chart_cards = []

            # A time trend is shown only when the file has an actual date/time
            # column AND an actual numeric measure.
            date_candidates = [c for c in df.columns if
                (any(token in str(c).lower() for token in ('date', 'datetime', 'timestamp'))
                 or pd.api.types.is_datetime64_any_dtype(df[c]))]
            if metric and date_candidates:
                date_col = date_candidates[0]
                trend_source = df[[date_col, metric]].copy()
                trend_source[date_col] = pd.to_datetime(trend_source[date_col], errors='coerce')
                trend_source = trend_source.dropna(subset=[date_col, metric]).sort_values(date_col)
                if not trend_source.empty:
                    trend = trend_source.groupby(date_col, as_index=False)[metric].sum()
                    fig = px.line(trend, x=date_col, y=metric, markers=True)
                    fig.update_traces(line=dict(color=pal['accent'], width=3), marker=dict(size=6))
                    fig.update_layout(height=250, margin=dict(l=8,r=8,t=8,b=8), showlegend=False, template='plotly_white')
                    chart_cards.append(('Metric Trend', f'{metric} over {date_col}', fig))

            # Numeric distribution: the x-axis is always an existing numeric field.
            if metric:
                fig = px.histogram(df.dropna(subset=[metric]), x=metric, nbins=20)
                fig.update_traces(marker_color=pal['accent'])
                fig.update_layout(height=250, margin=dict(l=8,r=8,t=8,b=8), showlegend=False, template='plotly_white')
                chart_cards.append(('Numeric Distribution', f'Distribution of {metric}', fig))

            # Category mix: the category field is selected from real source columns.
            if cat_main:
                cat_source = df[cat_main].dropna().astype(str)
                cat_counts = cat_source.value_counts().head(7)
                if not cat_counts.empty:
                    fig = px.pie(values=cat_counts.values, names=cat_counts.index, hole=.52)
                    fig.update_traces(marker=dict(colors=[pal['accent'],pal['pink'],pal['purple'],pal['blue'],'#64748b','#d97706','#0d9488']), textinfo='percent')
                    fig.update_layout(height=250, margin=dict(l=0,r=0,t=8,b=8), showlegend=True, legend=dict(orientation='h',y=-.12,font=dict(size=9)), template='plotly_white')
                    chart_cards.append(('Category Mix', f'{cat_main} distribution', fig))

            # Group comparison needs one real categorical and one real numeric field.
            if cat_main and metric:
                grouped_source = df[[cat_main, metric]].dropna()
                if not grouped_source.empty:
                    grouped = grouped_source.groupby(cat_main, observed=False)[metric].sum().sort_values(ascending=False).head(12)
                    if not grouped.empty:
                        grouped_plot = grouped.rename_axis(cat_main).reset_index(name=f'Total {metric}')
                        fig = px.bar(grouped_plot, x=cat_main, y=f'Total {metric}', color=cat_main)
                        fig.update_layout(height=270, margin=dict(l=5,r=5,t=8,b=8), showlegend=False, template='plotly_white', xaxis_tickangle=-30)
                        chart_cards.append(('Group Comparison', f'{metric} by {cat_main}', fig))

            # Compare two numeric columns only if both are present in the upload.
            if len(numeric) >= 2:
                x_field, y_field = numeric[0], numeric[1]
                pair = df[[x_field, y_field]].dropna()
                if not pair.empty:
                    fig = px.scatter(pair, x=x_field, y=y_field)
                    fig.update_traces(marker=dict(color=pal['purple'], opacity=.78, size=7))
                    fig.update_layout(height=270, margin=dict(l=5,r=5,t=8,b=8), template='plotly_white')
                    chart_cards.append(('Numeric Relationship', f'{y_field} vs {x_field}', fig))

            # No synthetic Data Quality chart: missing/duplicate information is
            # already represented by the KPI tiles, not invented pseudo-columns.

            rail, area = st.columns([0.78, 5.8], gap='medium')
            with rail:
                kpis = [
                    ('ROWS', f'{len(df):,}', pal['accent']),
                    ('COLUMNS', f'{len(df.columns):,}', pal['pink']),
                ]
                if len(categorical) > 0:
                    kpis.append(('CATEGORY FIELDS', f'{len(categorical):,}', pal['purple']))
                if len(date_candidates) > 0:
                    kpis.append(('DATE FIELDS', f'{len(date_candidates):,}', pal['blue']))
                if len(numeric) > 0:
                    kpis.append(('NUMERIC FIELDS', f'{len(numeric):,}', pal['blue']))
                kpis.extend([
                    ('MISSING CELLS', f'{missing:,}', pal['accent']),
                    ('DUPLICATES', f'{duplicates:,}', pal['pink']),
                ])
                for label, value, color in kpis:
                    st.markdown(f'<div class="kpi-tile" style="background:{color}"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div></div>', unsafe_allow_html=True)
            with area:
                if chart_cards:
                    for row_start in range(0, len(chart_cards), 3):
                        cols = st.columns(3, gap='small')
                        for col, card in zip(cols, chart_cards[row_start:row_start+3]):
                            title, subtitle, figure = card
                            with col:
                                card_box = st.container()
                                with card_box:
                                    st.markdown(f'<span class="dash-card-marker"></span><div class="dash-card"><h3>{title}</h3><div class="dash-sub">{subtitle}</div></div>', unsafe_allow_html=True)
                                    st.plotly_chart(figure, use_container_width=True, config={'displayModeBar':False})
                else:
                    st.info('No charts can be created from this dataset yet. Add numeric or categorical columns to enable visualizations.')

                if numeric:
                    with st.expander('Explore numeric statistics'):
                        st.dataframe(df[numeric].describe().T, use_container_width=True)
                    if len(numeric) > 1:
                        with st.expander('Compare numeric fields'):
                            sx, sy = st.columns(2)
                            with sx: x_metric = st.selectbox('X-axis', numeric, index=0, key='dash_x_metric')
                            with sy: y_metric = st.selectbox('Y-axis', numeric, index=1, key='dash_y_metric')
                            st.plotly_chart(px.scatter(df, x=x_metric, y=y_metric, title=f'{y_metric} vs {x_metric}', trendline=None), use_container_width=True)
        with t2:
            st.subheader('What the data is telling you')
            for i,item in enumerate(insights,1): st.markdown(f'**{i}.** {item}')
            st.divider(); st.subheader('Narration text')
            st.write(st.session_state.get('voice_spoken_text', ' '.join(insights)))
            st.caption('The audio player is shown above the tabs so it is available as soon as the dashboard loads.')
        with t3:
            st.subheader('Ask questions about your dataset')
            st.caption('AI provider order: Gemini → local Ollama → built-in Python analytics. Gemini is not required.')
            if 'chat_history' not in st.session_state: st.session_state.chat_history=[]
            for item in st.session_state.chat_history:
                with st.chat_message(item['role']): st.write(item['content'])
            question=st.chat_input('Example: Which category has the highest total sales?')
            if question:
                st.session_state.chat_history.append({'role':'user','content':question})
                answer,source=ai_answer(question,df,insights,gemini_key,ollama_url,ollama_model)
                st.session_state.chat_history.append({'role':'assistant','content':answer+'\n\n_Answer source: '+source+'_'}); st.rerun()
            st.markdown('**🎤 Voice question (optional)**')
            try:
                from audio_recorder_streamlit import audio_recorder
                audio_bytes=audio_recorder(text='Click to record',recording_color='#e74c3c',neutral_color='#315c91',icon_name='microphone')
                if audio_bytes:
                    st.audio(audio_bytes,format='audio/wav')
                    if st.button('Transcribe and ask'):
                        import speech_recognition as sr
                        recognizer=sr.Recognizer()
                        with sr.AudioFile(io.BytesIO(audio_bytes)) as source: audio_data=recognizer.record(source)
                        transcript=recognizer.recognize_google(audio_data,language=LANGUAGES[language]+'-IN' if language!='English' else 'en-IN')
                        answer,source=ai_answer(transcript,df,insights,gemini_key,ollama_url,ollama_model)
                        st.session_state.chat_history.extend([{'role':'user','content':transcript},{'role':'assistant','content':answer+'\n\n_Answer source: '+source+'_'}]); st.rerun()
            except ImportError: st.info('Install optional voice-input packages from requirements.txt to enable microphone input.')
            except Exception as e: st.warning(f'Voice input could not be processed: {e}')
        with t4:
            st.subheader('Data preview'); st.dataframe(df.head(500),use_container_width=True)
            st.download_button('Download cleaned CSV',df.to_csv(index=False).encode('utf-8'),'cleaned_data.csv','text/csv')
    except Exception as e: st.error(f'Could not read or analyze this file: {e}')

st.markdown('---'); st.caption('Voxora AI · Multi-engine buildathon MVP · Validate insights before making business decisions.')