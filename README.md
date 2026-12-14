# Voxora AI

Upload a CSV or Excel file and get an instant dashboard, written insights, a **spoken briefing in 10 languages**, and a chat assistant that answers questions about your data.

## Features

- **Dashboard**: automatic KPIs and charts (trend, distribution, category mix, group comparison, relationships)
- **Smart insights**: totals, leaders and laggards, trends, correlations, outliers, data quality
- **Voice narration**: natural spoken briefing using neural voices, with a gTTS fallback
- **10 languages**: English, Hindi, Bengali, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam, Punjabi
- **Ask Your Data**: chat that understands rankings, filters, comparisons, trends, forecasts, correlations, outliers and recommendations
- **Works without any API key**; Gemini or Ollama are optional for richer answers

## Project files

```
voxanalytics_ai/
├── app.py                    # main Streamlit app
├── voxanalytics_brain.py     # chat engine, insights, narration, voice and translation
├── requirements.txt          # Python packages
└── README.md
```

> `app.py` and `voxanalytics_brain.py` must be in the **same folder**.

## Requirements

- Python 3.10 or newer
- Internet connection (needed for translation and neural voices)

`requirements.txt`:

```pip-requirements
streamlit>=1.40.0
pandas>=2.2.0
numpy>=1.26.0
plotly>=5.24.0
openpyxl>=3.1.5
xlrd>=2.0.1
gTTS>=2.5.4
google-genai>=1.0.0
audio-recorder-streamlit>=0.0.10
SpeechRecognition>=3.10.4
edge-tts
deep-translator
```

## How to run

### 1. Open a terminal in the project folder

**Windows (PowerShell):**

```powershell
cd "C:\path\to\voxanalytics_ai"
```

**macOS / Linux:**

```bash
cd /path/to/voxanalytics_ai
```

### 2. Create a virtual environment (first time only)

**Windows:**

```powershell
python -m venv .venv
```

**macOS / Linux:**

```bash
python3 -m venv .venv
```

### 3. Activate it

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```cmd
.venv\Scripts\activate.bat
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

You should see `(.venv)` at the start of your terminal line.

### 4. Install the packages (first time only)

```bash
pip install -r requirements.txt
```

### 5. Start the app

```bash
streamlit run app.py
```

The app opens in your browser at **http://localhost:8501**. To stop it, press `Ctrl + C` in the terminal.

## How to use

1. Upload a **CSV, XLSX or XLS** file on the first screen (or download the sample file to try it).
2. Pick the **Explanation language** in the left sidebar.
3. Wait a few seconds. The spoken briefing is prepared and plays automatically. If your browser blocks autoplay, press ▶ once.
4. Explore the tabs:
   - **Dashboard**: KPIs and charts
   - **AI Insights**: written findings and narration text
   - **Ask Your Data**: chat with your dataset (typed or by voice)
   - **Data Preview**: view and download the cleaned data
5. Click **Upload New File** to start again with another dataset.

### Example questions to ask

- Which product has the highest sales?
- Show top 3 region by sales
- Compare North vs South
- What is the trend of sales over time? Forecast the next month
- Is sales correlated with marketing spend?
- Are there any outliers?
- Any missing values?
- What should I do to improve sales?

You can also ask in Hindi or another Indian language.

## Optional: smarter answers with AI

The chat works on its own, but you can connect an AI model for more conversational answers. Python still computes the numbers, and the AI explains them.

| Option | How to enable |
|---|---|
| **Gemini** (cloud) | Paste your API key in the sidebar under **Gemini API key** |
| **Ollama** (local) | Install Ollama, run `ollama pull qwen2.5:3b`, keep it running, and use `http://localhost:11434` in the sidebar |

Order used: Gemini, then Ollama, then the built-in Python analyst.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ImportError: cannot import name 'make_narration'` | Your `voxanalytics_brain.py` is an old copy. Replace it with the latest one, delete the `__pycache__` folder, stop Streamlit with `Ctrl + C`, and run it again. |
| `No module named 'deep_translator'` | Run `pip install deep-translator` inside the activated `.venv`. |
| `No module named 'edge_tts'` | Run `pip install edge-tts`. |
| "Translation unavailable" or "too many requests" | Google's free translator is temporarily throttling your connection. Wait a minute and reload. The app retries automatically and falls back to MyMemory. |
| No sound plays | Press ▶ on the player (browsers can block autoplay), check your volume, and check your internet connection. |
| PowerShell says "running scripts is disabled" | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate the environment again. |
| Old code keeps running | The project may be in OneDrive and not synced. Right-click the files and choose **Always keep on this device**, or move the project outside OneDrive. |
| Port already in use | Run `streamlit run app.py --server.port 8502`. |
| Microphone question does not work | Make sure `audio-recorder-streamlit` and `SpeechRecognition` are installed, and allow microphone access in your browser. |

## Notes

- Translation, neural voices and voice questions need internet access.
- If the neural voice service is unavailable, or a language has no neural voice, the app uses gTTS automatically.
- Always validate insights before making business decisions.