import nltk
from nltk.corpus import wordnet as wn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans

# Download WordNet resources
nltk.download('wordnet')
nltk.download('omw-1.4')

# Input headlines
headlines = []
n = int(input("Enter number of headlines: "))

for i in range(n):
    headlines.append(input(f"Enter headline {i+1}: "))

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(headlines)

# Cosine Similarity
cos_sim = cosine_similarity(tfidf_matrix)

print("\nCosine Similarity Matrix:")
print(cos_sim)

# WordNet Similarity Example
word1 = input("\nEnter first word for WordNet similarity: ")
word2 = input("Enter second word for WordNet similarity: ")

syn1 = wn.synsets(word1)
syn2 = wn.synsets(word2)

if syn1 and syn2:
    similarity = syn1[0].wup_similarity(syn2[0])
    print(f"\nWordNet Similarity between '{word1}' and '{word2}': {similarity}")
else:
    print("\nWordNet similarity not available for given words.")

# K-Means Clustering
k = int(input("\nEnter number of clusters: "))
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans.fit(tfidf_matrix)

print("\nCluster Assignments:")
for i, label in enumerate(kmeans.labels_):
    print(f"Headline {i+1}: Cluster {label}")
