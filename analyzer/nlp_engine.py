
import re
import math
from collections import Counter
import nltk
from nltk.stem import PorterStemmer, WordNetLemmatizer

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "am", "be",
    "been", "being", "to", "of", "in", "on", "at", "for", "from",
    "by", "with", "and", "or", "but", "if", "as", "it", "its",
    "this", "that", "these", "those", "i", "you", "he", "she",
    "we", "they", "them", "my", "your", "our", "their", "me",
    "do", "does", "did", "have", "has", "had", "will", "would",
    "can", "could", "should", "not", "no", "so", "than", "then",
    "too", "very", "also", "into", "about", "which", "who"
}

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

POS_MAP = {
    "NN": "Noun", "NNS": "Noun", "NNP": "Proper noun",
    "NNPS": "Proper noun", "VB": "Verb", "VBD": "Verb",
    "VBG": "Verb", "VBN": "Verb", "VBP": "Verb", "VBZ": "Verb",
    "JJ": "Adjective", "JJR": "Adjective", "JJS": "Adjective",
    "RB": "Adverb", "RBR": "Adverb", "RBS": "Adverb",
}


def clean_text(text):
    text = text.replace("\x00", " ")
    return re.sub(r"\s+", " ", text).strip()


def tfidf_keywords(text, limit=10):
    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    words = [w for w in words if w not in STOP_WORDS]
    if not words:
        return []

    counts = Counter(words)
    total = len(words)
    scores = {
        word: (count / total) * (math.log((total + 1) / (count + 1)) + 1)
        for word, count in counts.items()
    }

    return [
        {"term": word, "score": round(score, 4)}
        for word, score in sorted(
            scores.items(), key=lambda item: item[1], reverse=True
        )[:limit]
    ]


def analyze_text(raw_text):
    text = clean_text(raw_text)

    sentences = [
        s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()
    ]
    tokens = re.findall(r"\b[A-Za-z]+(?:'[A-Za-z]+)?\b", text.lower())
    filtered = [w for w in tokens if w not in STOP_WORDS]
    stems = [stemmer.stem(w) for w in filtered]

    lemmas = []
    lemma_available = True
    for word in filtered:
        try:
            lemmas.append(lemmatizer.lemmatize(word))
        except LookupError:
            lemma_available = False
            lemmas.append(word)

    pos_items = []
    pos_available = True
    try:
        tagged = nltk.pos_tag(tokens[:250])
        pos_items = [
            {"word": w, "tag": t, "label": POS_MAP.get(t[:2], "Other")}
            for w, t in tagged
        ]
    except LookupError:
        pos_available = False

    frequencies = Counter(filtered)
    top_words = frequencies.most_common(12)

    ngrams = {}
    for n, label in [(1, "unigrams"), (2, "bigrams"), (3, "trigrams")]:
        grams = Counter(
            tuple(filtered[i:i+n])
            for i in range(max(0, len(filtered) - n + 1))
        )
        ngrams[label] = [
            {"term": " ".join(g), "count": c}
            for g, c in grams.most_common(10)
        ]

    keywords = tfidf_keywords(text)

    summary = []
    if sentences:
        if len(sentences) <= 3:
            summary = sentences
        else:
            sentence_scores = []
            for sentence in sentences:
                score = sum(
                    frequencies.get(w, 0)
                    for w in re.findall(r"\b[a-zA-Z]+\b", sentence.lower())
                    if w not in STOP_WORDS
                )
                sentence_scores.append(score)

            best = sorted(
                range(len(sentences)),
                key=lambda i: sentence_scores[i],
                reverse=True
            )[:3]
            summary = [sentences[i] for i in sorted(best)]

    sentiment = {"label": "Unavailable", "compound": None}
    try:
        from nltk.sentiment import SentimentIntensityAnalyzer
        score = SentimentIntensityAnalyzer().polarity_scores(text)["compound"]
        label = (
            "Positive" if score >= 0.05
            else "Negative" if score <= -0.05
            else "Neutral"
        )
        sentiment = {"label": label, "compound": round(score, 3)}
    except LookupError:
        pass

    entities = []
    ner_available = False
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(text[:100000])
        entities = [
            {"text": ent.text, "label": ent.label_}
            for ent in doc.ents[:40]
        ]
        ner_available = True
    except Exception:
        entities = []
        ner_available = False

    return {
        "character_count": len(text),
        "word_count": len(tokens),
        "sentence_count": len(sentences),
        "unique_words": len(set(tokens)),
        "tokens": tokens[:80],
        "filtered_tokens": filtered[:80],
        "stems": stems[:80],
        "lemmas": lemmas[:80],
        "lemma_available": lemma_available,
        "pos_items": pos_items,
        "pos_available": pos_available,
        "top_words": [
            {"term": w, "count": c} for w, c in top_words
        ],
        "ngrams": ngrams,
        "keywords": keywords,
        "summary": summary,
        "sentiment": sentiment,
        "entities": entities,
        "ner_available": ner_available,
    }
