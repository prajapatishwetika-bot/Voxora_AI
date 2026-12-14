# Voxora AI: Project Documentation

> **Your Data. Your Language. Your Voice.**
> Voxora AI turns spreadsheets into spoken insights, so your data can speak.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Features](#4-features)
5. [Technology Stack](#5-technology-stack)
6. [System Architecture](#6-system-architecture)
7. [Module Description](#7-module-description)
8. [How the Intelligence Works](#8-how-the-intelligence-works)
9. [Installation and Usage](#9-installation-and-usage)
10. [Screenshots](#10-screenshots)
11. [Testing and Results](#11-testing-and-results)
12. [Limitations](#12-limitations)
13. [Future Scope](#13-future-scope)
14. [Conclusion](#14-conclusion)
15. [References](#15-references)

---

## 1. Introduction

Voxora AI is a web application built with Streamlit. A user uploads a CSV or Excel file and the app immediately produces:

- an interactive dashboard with KPIs and charts,
- written insights about the data,
- a **spoken briefing** in the language of the user's choice,
- a **chat assistant** that answers questions about the dataset.

The goal is to make data understandable to everyone, including people who are not comfortable with spreadsheets, statistics or English.

## 2. Problem Statement

Most business data sits in spreadsheets that are hard to read for non-technical users. Existing analytics tools have three common gaps:

- They are **visual only**, so users who prefer listening or who have limited literacy cannot use them easily.
- They are usually **English only**, which excludes millions of users who work in Indian regional languages.
- They require **skills** such as formulas, pivot tables or coding to ask even simple questions.

## 3. Objectives

1. Analyse CSV and Excel files automatically, with no manual setup.
2. Present the findings as a dashboard and as clear written insights.
3. Narrate the findings by voice in **10 languages**: English, Hindi, Bengali, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam and Punjabi.
4. Let users ask questions in plain language, including Indian languages.
5. Keep answers **trustworthy** by calculating every number with code instead of letting an AI guess.
6. Work without any paid API key, while allowing optional AI models for richer answers.

## 4. Features

| Feature | Description |
|---|---|
| File upload | Supports CSV, XLSX and XLS files. Numbers stored as text (for example `1,200` or `₹500`) are cleaned automatically. |
| Automatic profiling | Detects numeric, category and date columns, and counts missing cells and duplicate rows. |
| Executive dashboard | KPI tiles and charts: trend over time, distribution, category mix, group comparison and numeric relationship. Five colour themes. |
| Smart insights | Totals, averages, leaders and laggards, share of total, trends, strongest correlations, outliers and data quality. |
| Voice narration | A short, natural-sounding spoken briefing with numbers spoken in thousands, lakhs and crores. |
| Multilingual output | Translates the narration into the selected language before speaking. |
| Ask Your Data (chat) | Understands rankings, filters, comparisons, trends, forecasts, correlations, outliers, quality checks and recommendations. Follow-up questions such as "and by region?" are supported. |
| Voice questions | Users can record a question and have it transcribed and answered. |
| Optional AI | Google Gemini (cloud) or Ollama (local) can be connected for more conversational answers. |
| Data preview | View the cleaned data and download it as CSV. |

## 5. Technology Stack

| Area | Technology |
|---|---|
| Programming language | Python 3.10+ |
| User interface | Streamlit |
| Data processing | Pandas, NumPy |
| Charts | Plotly |
| Excel support | openpyxl, xlrd |
| Translation | Google Translate through `deep-translator`, with MyMemory and LibreTranslate as fallbacks |
| Text-to-speech | Microsoft neural voices through `edge-tts`, with gTTS as a fallback |
| Optional AI | Google Gemini (`google-genai`), Ollama |
| Voice input | `audio-recorder-streamlit`, `SpeechRecognition` |

## 6. System Architecture

### Overall workflow

```mermaid
flowchart TD
    A[User uploads CSV / Excel] --> B[Read and clean data]
    B --> C[Profile columns: numeric, category, date]
    C --> D[Dashboard: KPIs and charts]
    C --> E[Insight engine]
    E --> F[Spoken script]
    F --> G[Translate to chosen language]
    G --> H[Neural text-to-speech]
    H --> I[Audio player]
    C --> J[Chat: Ask Your Data]
    J --> K[Python analyst computes verified answer]
    K --> L{AI key available?}
    L -- Yes --> M[Gemini or Ollama explains the verified result]
    L -- No --> N[Built-in answer]
    M --> O[Reply to user]
    N --> O
```

### Narration pipeline

1. The insight engine writes a short script in natural spoken English (about 1,500 characters at most).
2. The script is translated into the selected language. If Google Translate is throttled, the app retries and then falls back to MyMemory.
3. The best available neural voice for that language is chosen (the India variant and a female voice are preferred).
4. The audio is generated and played in the browser. If no neural voice is available, gTTS is used instead.
5. If translation fails completely, an English voice reads the English text so the audio is never garbled.

### Chat pipeline

1. The user's question is matched to column names and category values, even with typos or plural forms.
2. The question type is detected: ranking, filter, comparison, trend, correlation, outlier, quality, summary or recommendation.
3. Python computes the answer from the full dataset.
4. If a Gemini key or an Ollama server is available, the model receives a data brief, the chat history and the verified result, and explains it in natural language.
5. If neither is available, the verified result is shown directly.

## 7. Module Description

### `app.py`
The main Streamlit application.

- Page layout, styling and the landing screen
- File reading and cleaning
- Dashboard (KPIs, charts, themes)
- Narration player
- Tabs: Dashboard, AI Insights, Ask Your Data, Data Preview

### `voxanalytics_brain.py`
The intelligence module.

| Function | Purpose |
|---|---|
| `make_insights` | Builds the written findings (leaders, trends, correlations, outliers, quality). |
| `local_answer` / `ask_local_question` | The built-in analyst that answers questions with no API key. |
| `ai_answer` | Sends a rich data brief and a verified result to Gemini or Ollama, with history for follow-ups. |
| `make_narration` | Writes the natural spoken briefing. |
| `narration_translate` | Translates the narration with retries and fallbacks, and never stores failures. |
| `synthesize_speech` | Picks a neural voice for the language and generates audio, with gTTS as a fallback. |

## 8. How the Intelligence Works

### Python calculates, AI explains
The central design decision is that **every number in an answer is computed by Python on the full dataset**. When an AI model is connected, it only receives these verified results together with a summary of the data, and is instructed never to invent figures. This avoids the most common failure of AI data assistants, which is confident but wrong numbers.

### Types of questions understood

| Type | Example |
|---|---|
| Ranking | "Which product has the highest sales?", "Top 3 regions by sales" |
| Filter | "Sales in North" |
| Comparison | "Compare Jeans vs Shirts" |
| Trend and forecast | "What is the sales trend over time?", "Forecast next month" |
| Correlation | "Is sales related to marketing spend?" |
| Outliers | "Are there any unusual values?" |
| Data quality | "Any missing values or duplicates?" |
| Summary | "Give me an overview" |
| Recommendations | "What should I do to improve sales?" |
| Follow-ups | "And by region?" |

### Language handling
Questions written in Indian-language scripts are translated to English for analysis, and answers are translated back. When an AI model is connected, it replies directly in the language of the question.

## 9. Installation and Usage

### Requirements
- Python 3.10 or newer
- An internet connection (for translation and neural voices)

### Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. Install packages
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

The app opens at **http://localhost:8501**.

### Usage
1. Upload a CSV or Excel file.
2. Choose the explanation language in the sidebar.
3. Listen to the spoken briefing and explore the dashboard.
4. Open **Ask Your Data** and type or record a question.

### Optional AI setup
- **Gemini:** paste an API key in the sidebar.
- **Ollama:** install Ollama, run `ollama pull qwen2.5:3b`, and keep the default URL `http://localhost:11434`.

## 10. Screenshots

> Replace the placeholders below with your own screenshots, saved in a `screenshots/` folder.

| Screen | Image |
|---|---|
| Landing page | `![Landing page](screenshots/landing.png)` |
| Dashboard | `![Dashboard](screenshots/dashboard.png)` |
| Voice narration player | `![Narration](screenshots/narration.png)` |
| Ask Your Data chat | `![Chat](screenshots/chat.png)` |

## 11. Testing and Results

The application was tested with:

- a small sample business dataset (dates, products, regions, sales, marketing spend and leads), and
- a real-world CSV dataset (Z-Alizadeh Sani).

| Test | Result |
|---|---|
| CSV and Excel upload | Files load, and text numbers are cleaned |
| Dashboard generation | KPIs and charts appear for the detected columns |
| Questions on the sample data | Rankings, filters, comparisons, trends, correlations, outliers and quality checks returned correct results |
| Follow-up questions | Context from the previous question is reused |
| Narration in Hindi and Bengali | Translated and spoken with Hindi and Bengali neural voices |
| Translation failure | The app retries, falls back to another translator, and uses an English voice if all translation fails |

> Add your own test results and observations here.

## 12. Limitations

- Translation and neural voices **need internet access**.
- Google's free translator can temporarily throttle requests. The app retries and falls back, but delays can still occur.
- Some languages (for example Punjabi) may not have a neural voice and then use gTTS, which sounds less natural.
- Very large files may be slow, because the data is processed in memory.
- Forecasts use a simple linear projection and are only indicative.
- Insights show patterns and correlations, not proof of cause. Users should validate findings before making decisions.
- Data is not stored permanently. Closing the app clears the session.

## 13. Future Scope

- Support more languages and let users choose between voices and speaking speed.
- Export the analysis as a PDF or PowerPoint report.
- Connect to databases and live data sources.
- Add stronger forecasting models and anomaly detection.
- Add spoken answers in the chat, so the full conversation can be voice-only.
- Add user accounts and saved reports.
- Offer a fully offline mode with local translation and speech models.

## 14. Conclusion

Voxora AI shows that data analysis does not have to be limited to people who know spreadsheets or English. By combining automatic analysis, a trustworthy question-answering engine and natural multilingual voice narration, it lets users hear and ask about their data in their own language. Because all numbers are calculated with code and AI is used only to explain them, the results stay reliable while remaining easy to understand.

## 15. References

- Streamlit documentation: https://docs.streamlit.io
- Pandas documentation: https://pandas.pydata.org/docs
- Plotly documentation: https://plotly.com/python
- edge-tts: https://github.com/rany2/edge-tts
- deep-translator: https://github.com/nidhaloff/deep-translator
- gTTS: https://gtts.readthedocs.io
- Google Gemini API: https://ai.google.dev
- Ollama: https://ollama.com