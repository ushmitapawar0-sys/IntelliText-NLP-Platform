# IntelliText – Complete NLP Analyzer

A Django-based English text analysis prototype demonstrating text preprocessing, tokenization, stopword removal, stemming, lemmatization, POS tagging, N-grams, TF-IDF keywords, VADER sentiment, extractive summarization, word frequency and optional spaCy NER.

## Setup (Windows PowerShell)

```powershell
py -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m nltk.downloader wordnet omw-1.4 averaged_perceptron_tagger_eng vader_lexicon
python -m spacy download en_core_web_sm
python manage.py migrate
python manage.py runserver
```

Open http://127.0.0.1:8000/

If PowerShell blocks activation, run:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

## Features and limitations
- English text or selectable-text PDF input.
- PDF upload limit is 8 MB; text limit is 100,000 characters.
- Scanned PDFs require OCR and are not supported in this MVP.
- POS, lemmatization and sentiment require the NLTK data downloads above.
- NER requires the spaCy `en_core_web_sm` model.
- Sentiment is a general-purpose lexicon result, not scientific-paper quality assessment.
- The summary is extractive (selects original sentences), not a generative summary.
- No RAG, user accounts, trained research-paper classifier, or persistent paper library in this MVP.

## Academic integrity
Run the application, test it with your own sample text, capture actual screenshots and update the report with observed results before submission. Do not report unperformed tests as passed.
