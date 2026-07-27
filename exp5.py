import nltk
from nltk import word_tokenize, pos_tag

# Download required resources
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')

text = input("Enter legal text: ")

# Tokenize (use preserve_line to avoid sent_tokenize/punkt_tab lookups)
try:
	tokens = word_tokenize(text, preserve_line=True)
except Exception:
	tokens = text.split()

tags = pos_tag(tokens)

print("\nDetected Named Entities:")

count = 0

for word, tag in tags:
	if tag == "NNP":
		print(word, "-> ENTITY")
		count += 1

try:
	actual = int(input("\nEnter actual number of entities: "))
except Exception:
	actual = 0

if count == 0 and actual == 0:
	accuracy = 100.0
elif max(count, actual) == 0:
	accuracy = 0.0
else:
	accuracy = (min(count, actual) / max(count, actual)) * 100

print("\nPredicted Entities:", count)
print("NER Accuracy:", round(accuracy, 2), "%")