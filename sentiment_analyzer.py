# Sentiment Analysis using NLP - NLTK & TextBlob
# Author: Mohan Sai Dhanekula
# Application: Movie Review Classification

from textblob import TextBlob
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import pandas as pd
import numpy as np

print("="*70)
print("SENTIMENT ANALYSIS - NLP PROJECT")
print("="*70)

# Sample movie reviews for analysis
reviews = [
    "This movie was absolutely fantastic! Best film I've seen this year.",
    "Terrible waste of time. The plot was boring and acting was awful.",
    "Amazing cinematography and great performances by all actors.",
    "Worst movie ever. I want my money back.",
    "It was okay, nothing special but not bad either.",
    "Incredible story with unexpected twists. Highly recommended!",
    "Disappointing. Expected much more from this director.",
    "Brilliant masterpiece! A must-watch for everyone.",
    "Poor script and weak character development.",
    "Absolutely loved it! Will watch it again."
]

labels = ['Positive', 'Negative', 'Positive', 'Negative', 'Neutral',
          'Positive', 'Negative', 'Positive', 'Negative', 'Positive']

print("\n1. Dataset Information:")
print(f"   - Total reviews: {len(reviews)}")
print(f"   - Sentiment classes: Positive, Negative, Neutral")

# Analyze using TextBlob
print("\n2. TextBlob Sentiment Analysis:")
print("   " + "-"*60)

textblob_predictions = []
for i, review in enumerate(reviews):
    blob = TextBlob(review)
    polarity = blob.sentiment.polarity
    
    # Classify based on polarity
    if polarity > 0.1:
        sentiment = 'Positive'
    elif polarity < -0.1:
        sentiment = 'Negative'
    else:
        sentiment = 'Neutral'
    
    textblob_predictions.append(sentiment)
    print(f"   Review {i+1}: {sentiment} (Polarity: {polarity:.3f})")

# Calculate TextBlob accuracy
textblob_correct = sum([1 for i in range(len(labels)) if textblob_predictions[i] == labels[i]])
textblob_accuracy = (textblob_correct / len(labels)) * 100

print(f"\n   TextBlob Accuracy: {textblob_accuracy:.1f}%")

# Analyze using NLTK VADER
print("\n3. NLTK VADER Sentiment Analysis:")
print("   " + "-"*60)

sia = SentimentIntensityAnalyzer()
vader_predictions = []

for i, review in enumerate(reviews):
    scores = sia.polarity_scores(review)
    compound = scores['compound']
    
    # Classify based on compound score
    if compound >= 0.05:
        sentiment = 'Positive'
    elif compound <= -0.05:
        sentiment = 'Negative'
    else:
        sentiment = 'Neutral'
    
    vader_predictions.append(sentiment)
    print(f"   Review {i+1}: {sentiment} (Compound: {compound:.3f})")

# Calculate VADER accuracy
vader_correct = sum([1 for i in range(len(labels)) if vader_predictions[i] == labels[i]])
vader_accuracy = (vader_correct / len(labels)) * 100

print(f"\n   VADER Accuracy: {vader_accuracy:.1f}%")

# Sample predictions with actual labels
print("\n4. Detailed Comparison (First 5 Reviews):")
print("   " + "-"*60)
for i in range(min(5, len(reviews))):
    print(f"\n   Review {i+1}: \"{reviews[i][:50]}...\"")
    print(f"   Actual: {labels[i]}")
    print(f"   TextBlob: {textblob_predictions[i]}")
    print(f"   VADER: {vader_predictions[i]}")
    status = "✓" if vader_predictions[i] == labels[i] else "✗"
    print(f"   Status: {status}")

print("\n" + "="*70)
print("OUTPUT SUMMARY:")
print(f"  ✓ TextBlob Accuracy: {textblob_accuracy:.1f}%")
print(f"  ✓ VADER Accuracy: {vader_accuracy:.1f}%")
print(f"  ✓ Total Reviews Analyzed: {len(reviews)}")
print(f"  ✓ Best Model: {'VADER' if vader_accuracy > textblob_accuracy else 'TextBlob'}")
print("="*70)

print("\n5. Sentiment Distribution:")
positive_count = sum([1 for p in vader_predictions if p == 'Positive'])
negative_count = sum([1 for p in vader_predictions if p == 'Negative'])
neutral_count = sum([1 for p in vader_predictions if p == 'Neutral'])

print(f"   - Positive: {positive_count} ({positive_count/len(reviews)*100:.1f}%)")
print(f"   - Negative: {negative_count} ({negative_count/len(reviews)*100:.1f}%)")
print(f"   - Neutral: {neutral_count} ({neutral_count/len(reviews)*100:.1f}%)")
