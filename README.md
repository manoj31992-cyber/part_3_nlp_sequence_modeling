# Part 3: NLP and Sequence Modeling

## Overview
A complete NLP pipeline for **Customer Support Sentiment Classification** — classifying customer messages as **positive**, **neutral**, or **negative** using both classical ML and deep learning approaches.

---

## Dataset
**File:** `customer_support_text_classification.csv`  
**Records:** 1,500 customer support tickets  
**Target:** `sentiment_label` — Positive / Neutral / Negative  
**Input:** `customer_message` — raw text  
**Source:** [Shared Drive Folder](https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing)

---

## Project Structure
```
part-3-nlp-sequence-modeling/
│
├── README.md
├── notebook.ipynb                          # Full pipeline notebook
├── requirements.txt
├── customer_support_text_classification.csv
└── results/
    ├── class_distribution.png              # EDA plots
    ├── baseline_confusion_matrices.png     # NB + LR confusion matrices
    ├── lstm_training_history.png           # LSTM accuracy/loss curves
    ├── model_evaluation.png                # Model comparison bar chart
    ├── model_evaluation.csv                # Accuracy & F1 scores
    └── sample_predictions.txt             # 10 sample predictions
```

---

## Tasks Completed

### Task 1 — Dataset Understanding
- 1,500 records, 3 balanced sentiment classes (~33% each)
- Average message length: ~13 words
- No missing values
- Channels: chat, phone, email, social

### Task 2 — Text Preprocessing
Pipeline applied to all messages:
1. Lowercasing
2. Ticket number pattern removal (`My ticket number is XXXXX`)
3. Digit removal
4. Special character removal
5. Tokenization
6. Stopword removal (custom list, no external downloads)
7. Short-word filter (≤1 character)

### Task 3 — Text Vectorization
Three vectorization methods implemented and explained:
- **Bag of Words** (CountVectorizer, 5000 features)
- **TF-IDF** (TfidfVectorizer, unigrams + bigrams, 5000 features)
- **Tokenizer Sequences** (integer-encoded, padded to 30 tokens — for LSTM)

### Task 4 — Baseline Models
| Model | Vectorizer | Test Accuracy | Macro F1 |
|-------|-----------|--------------|----------|
| Naive Bayes | Bag of Words | 1.00 | 1.00 |
| Logistic Regression | TF-IDF | 1.00 | 1.00 |

> **Note:** The dataset uses templated customer messages with consistent vocabulary per sentiment class, which explains the near-perfect scores. This is expected behavior for this structured dataset — real-world sentiment datasets would show more variability.

### Task 5 — LSTM Sequence Model

Architecture:
```
Input Sequence (30 tokens)
→ Embedding (5000 vocab, 64 dims)
→ LSTM (64 units)
→ Dropout (0.4)
→ Dense (32, ReLU)
→ Dense (3, Softmax)

Loss: Sparse Categorical Crossentropy
Optimizer: Adam
Metric: Accuracy
```

| Model | Test Accuracy | Macro F1 |
|-------|--------------|----------|
| LSTM | 1.00 | 1.00 |

### Task 6 — Attention & Transformer Reflection
- **RNN limitations**: vanishing gradients prevent long-range memory retention
- **LSTM solution**: forget/input/output gates + dedicated cell state memory lane
- **Attention**: allows decoder to dynamically focus on any encoder token at each decoding step
- **Transformers**: fully parallel self-attention, scales to billions of parameters — powers BERT, GPT-4, Claude, Gemini

---

## Setup & Reproduction

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run notebook
```bash
jupyter notebook notebook.ipynb
```

---

## Key Insights
1. **Classical ML (TF-IDF + LR) is highly competitive** for structured short-text tasks
2. **LSTM captures sequential patterns** better for longer, complex text
3. **Text vectorization is essential** — ML models require numerical input; no model can process raw strings
4. **Transformers dominate modern NLP** because they overcome RNN's sequential bottleneck with parallel attention
