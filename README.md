# BBC News Text Classification

A simple, end-to-end pipeline on the **BBC News** dataset (5 categories: business, entertainment, politics, sport, tech).  
You get:
- **Baseline**: TF‑IDF + Logistic Regression / Naive Bayes
- **Transformer**: DistilBERT fine‑tuning via  Transformers/Trainer
- **Mini deployment**: Streamlit app (`app.py`)
- **Ethics**: brief considerations and mitigations

## 1) Setup

```bash
# (Optional) Create a virtual environment
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 2) Dataset

This project supports two common formats of the BBC dataset:

1. **CSV** (e.g., Kaggle's `bbc-text.csv`) with columns: `text`, `category`  
2. **Folder of text files** (original BBC split): `bbc/<label>/*.txt` where labels are  
   `business, entertainment, politics, sport, tech`

In the notebook, set:
```python
DATA_SOURCE = 'csv'   # or 'dir'
CSV_PATH    = 'path/to/bbc-text.csv'
DIR_ROOT    = 'path/to/bbc'
```

> If using Kaggle, download the dataset via the Kaggle UI or API and place it in your working directory.

## 3) Run the Notebook

Open **assignment.ipynb** and run all cells.  
It will:
- Clean text (lowercase, remove punctuation & stopwords, lemmatize/stem)
- Train baseline(s) and save the best pipeline under `models/`
- Fine‑tune DistilBERT and save under `models/transformer/best/`
- Compare results and show a confusion matrix

## 4) Run the App

After training models (or copying pre-trained artifacts into `models/`):

```bash
streamlit run app.py
```

Type a paragraph and get:
- Predicted category
- Confidence scores (if available)

## 5) Dependencies

See `requirements.txt`. Key libs:
- scikit-learn, nltk, pandas, numpy, matplotlib, joblib
- transformers, datasets, torch, accelerate, evaluate
- streamlit



## 6) Project Structure

```
.
├── assignment.ipynb
├── app.py
├── requirements.txt
├── models/                        # created after training
│   └── transformer/
│       └── best/                  # fine-tuned DistilBERT + tokenizer
└── data/                          # (optional) where you place CSV or folders
```

## 8) Notes

- GPU strongly recommended for the Transformer. If on CPU, reduce epochs/batch size.
- The notebook is resilient to either CSV or folder dataset formats.
- If your CSV columns differ, adjust the loader accordingly.
