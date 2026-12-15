
import re
import nltk
import numpy as np
import pandas as pd
import gensim.downloader as api

from nltk.corpus import movie_reviews
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline

nltk.download("movie_reviews")

documents = []

for category in movie_reviews.categories():
    for fileid in movie_reviews.fileids(category):
        text = movie_reviews.raw(fileid)
        label = 1 if category == "pos" else 0
        documents.append((text, label))

df = pd.DataFrame(documents, columns=["text", "label"])

df = df.sample(n=1000, random_state=42).reset_index(drop=True)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)

X = df["clean_text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tfidf_model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_features=10000)),
    ("classifier", LogisticRegression(max_iter=1000))
])

tfidf_model.fit(X_train, y_train)

tfidf_predictions = tfidf_model.predict(X_test)

tfidf_accuracy = accuracy_score(y_test, tfidf_predictions)
tfidf_f1 = f1_score(y_test, tfidf_predictions, average="macro")
tfidf_cm = confusion_matrix(y_test, tfidf_predictions)

print("\nTF-IDF BASELINE")
print("Accuracy:", tfidf_accuracy)
print("Macro F1:", tfidf_f1)
print("Confusion Matrix:\n", tfidf_cm)
print("\nClassification Report:\n", classification_report(y_test, tfidf_predictions, target_names=["Negative", "Positive"]))

vectorizer = tfidf_model.named_steps["tfidf"]
classifier = tfidf_model.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()
coefficients = classifier.coef_[0]

top_positive = np.argsort(coefficients)[-10:][::-1]
top_negative = np.argsort(coefficients)[:10]

print("\n10 MOST IMPORTANT POSITIVE WORDS")
for index in top_positive:
    print(feature_names[index], coefficients[index])

print("\n10 MOST IMPORTANT NEGATIVE WORDS")
for index in top_negative:
    print(feature_names[index], coefficients[index])

print("\nLOADING GLOVE EMBEDDINGS")

glove = api.load("glove-wiki-gigaword-50")

for word in ["king", "computer"]:
    print("\n5 nearest words to", word)
    print(glove.most_similar(word, topn=5))

analogy = glove.most_similar(
    positive=["king", "woman"],
    negative=["man"],
    topn=5
)

print("\nKING - MAN + WOMAN")
print(analogy)

def sentence_vector(sentence):
    words = sentence.split()

    vectors = [
        glove[word]
        for word in words
        if word in glove
    ]

    if len(vectors) == 0:
        return np.zeros(50)

    return np.mean(vectors, axis=0)

X_train_vectors = np.array([
    sentence_vector(text) for text in X_train
])

X_test_vectors = np.array([
    sentence_vector(text) for text in X_test
])

embedding_model = LogisticRegression(max_iter=1000)

embedding_model.fit(X_train_vectors, y_train)

embedding_predictions = embedding_model.predict(X_test_vectors)

embedding_accuracy = accuracy_score(y_test, embedding_predictions)
embedding_f1 = f1_score(y_test, embedding_predictions, average="macro")

print("\nGLOVE EMBEDDING RESULTS")
print("Accuracy:", embedding_accuracy)
print("Macro F1:", embedding_f1)

print("\nMODEL COMPARISON")
print("TF-IDF Accuracy:", tfidf_accuracy)
print("GloVe Accuracy:", embedding_accuracy)

print("\nTF-IDF Macro F1:", tfidf_f1)
print("GloVe Macro F1:", embedding_f1)
