
import re
import time
import nltk
import numpy as np
import pandas as pd
import torch

from nltk.corpus import movie_reviews
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    pipeline
)

nltk.download("movie_reviews")

torch.manual_seed(42)
np.random.seed(42)

device = 0 if torch.cuda.is_available() else -1

print("Using device:", "GPU" if device == 0 else "CPU")

texts = []
labels = []

for category in movie_reviews.categories():
    for fileid in movie_reviews.fileids(category):
        text = movie_reviews.raw(fileid)
        label = 1 if category == "pos" else 0
        texts.append(text)
        labels.append(label)

df = pd.DataFrame({"text": texts, "label": labels})
df = df.sample(n=1000, random_state=42).reset_index(drop=True)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join(text.split()[:40])

df["text"] = df["text"].apply(clean_text)

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nDATASET")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\n1. DISTILBERT TOKENIZER")

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

sentences = [
    "I love learning deep learning.",
    "The movie was not very interesting."
]

for sentence in sentences:
    encoded = tokenizer(sentence)

    print("\nSentence:", sentence)
    print("Tokens:", tokenizer.convert_ids_to_tokens(encoded["input_ids"]))
    print("Input IDs:", encoded["input_ids"])
    print("Attention Mask:", encoded["attention_mask"])

print("\n2. SENTIMENT ANALYSIS PIPELINE")

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    device=device
)

sentiment_sentences = [
    "I really enjoyed this movie.",
    "This product is terrible.",
    "The experience was wonderful."
]

for sentence in sentiment_sentences:
    print(sentence)
    print(sentiment_pipeline(sentence))

print("\n3. NER PIPELINE")

ner_pipeline = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple",
    device=device
)

ner_sentences = [
    "Ravi works at Google in Chennai.",
    "Elon Musk founded SpaceX.",
    "Microsoft is headquartered in the United States."
]

for sentence in ner_sentences:
    print("\nSentence:", sentence)
    print(ner_pipeline(sentence))

print("\n4. TF-IDF BASELINE")

tfidf_model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_features=10000)),
    ("classifier", LogisticRegression(max_iter=1000))
])

start_time = time.perf_counter()
tfidf_model.fit(X_train, y_train)
tfidf_training_time = time.perf_counter() - start_time

start_time = time.perf_counter()
tfidf_predictions = tfidf_model.predict(X_test)
tfidf_inference_time = time.perf_counter() - start_time

tfidf_accuracy = accuracy_score(y_test, tfidf_predictions)
tfidf_f1 = f1_score(y_test, tfidf_predictions, average="macro")

print("TF-IDF Accuracy:", tfidf_accuracy)
print("TF-IDF Macro F1:", tfidf_f1)
print("TF-IDF Training Time:", round(tfidf_training_time, 2), "seconds")
print("TF-IDF Inference Time:", round(tfidf_inference_time, 4), "seconds")

print("\n5. PREPARING DATA FOR DISTILBERT")

train_dataset = Dataset.from_dict({
    "text": X_train.tolist(),
    "label": y_train.tolist()
})

test_dataset = Dataset.from_dict({
    "text": X_test.tolist(),
    "label": y_test.tolist()
})

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=128
    )

tokenized_train = train_dataset.map(
    tokenize_function,
    batched=True
)

tokenized_test = test_dataset.map(
    tokenize_function,
    batched=True
)

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

print("\n6. LOADING DISTILBERT MODEL")

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2,
    id2label={
        0: "NEGATIVE",
        1: "POSITIVE"
    },
    label2id={
        "NEGATIVE": 0,
        "POSITIVE": 1
    }
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="macro")
    }

training_args = TrainingArguments(
    output_dir="./distilbert_results",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    report_to="none",
    seed=42
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

print("\n7. FINE-TUNING DISTILBERT")

start_time = time.perf_counter()
trainer.train()

if torch.cuda.is_available():
    torch.cuda.synchronize()

distilbert_training_time = time.perf_counter() - start_time

print("\n8. DISTILBERT EVALUATION")

evaluation_results = trainer.evaluate()

distilbert_accuracy = evaluation_results["eval_accuracy"]
distilbert_f1 = evaluation_results["eval_f1"]

print("DistilBERT Accuracy:", distilbert_accuracy)
print("DistilBERT Macro F1:", distilbert_f1)
print("DistilBERT Training Time:", round(distilbert_training_time, 2), "seconds")

print("\n9. DISTILBERT INFERENCE TIME")

distilbert_pipeline = pipeline(
    "text-classification",
    model=trainer.model,
    tokenizer=tokenizer,
    device=device
)

start_time = time.perf_counter()

distilbert_predictions = distilbert_pipeline(
    X_test.tolist(),
    batch_size=16,
    truncation=True
)

if torch.cuda.is_available():
    torch.cuda.synchronize()

distilbert_inference_time = time.perf_counter() - start_time

print("DistilBERT Inference Time:",
      round(distilbert_inference_time, 4), "seconds")

print("\n10. MODEL COMPARISON")

comparison = pd.DataFrame({
    "Model": ["TF-IDF + Logistic Regression", "DistilBERT"],
    "Accuracy": [tfidf_accuracy, distilbert_accuracy],
    "Macro F1": [tfidf_f1, distilbert_f1],
    "Training Time (seconds)": [
        tfidf_training_time,
        distilbert_training_time
    ],
    "Inference Time (seconds)": [
        tfidf_inference_time,
        distilbert_inference_time
    ]
})

print(comparison.to_string(index=False))

print("\n11. SAVING FINE-TUNED MODEL")

trainer.save_model("./distilbert_sentiment_model")
tokenizer.save_pretrained("./distilbert_sentiment_model")

print("Model and tokenizer saved successfully!")
