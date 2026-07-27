import numpy as np
import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD


docs = []

n = int(input("Enter number of documents: "))
for i in range(n):
	docs.append(input("Enter document: "))

query = input("\nEnter search query: ")

# Stemmer-based analyzer using regex tokenization (avoids NLTK data downloads)
stemmer = PorterStemmer()
def stem_analyzer(doc):
	words = re.findall(r"\b\w+\b", doc.lower())
	tokens = [stemmer.stem(w) for w in words if w.isalpha()]
	tokens += [' '.join([tokens[i], tokens[i+1]]) for i in range(len(tokens)-1)] if len(tokens) > 1 else []
	return tokens

vectorizer = TfidfVectorizer(analyzer=stem_analyzer, stop_words=None, min_df=1)
X = vectorizer.fit_transform(docs)

query_vec = vectorizer.transform([query])

scores = cosine_similarity(query_vec, X)

print("\nTF-IDF Similarity Scores:")
for i, s in enumerate(scores[0]):
	print("Document", i+1, ":", round(s, 3))

svd = TruncatedSVD(n_components=2)
X_lsa = svd.fit_transform(X)
query_lsa = svd.transform(query_vec)

lsa_scores = cosine_similarity(query_lsa, X_lsa)

print("\nLSA Similarity Scores:")
for i, s in enumerate(lsa_scores[0]):
	print("Document", i+1, ":", round(s, 3))

best = int(np.argmax(lsa_scores[0]))
print("\nMost Relevant Document:")
print(docs[best])