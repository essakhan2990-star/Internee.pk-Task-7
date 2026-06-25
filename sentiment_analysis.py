# Internship Feedback Sentiment Analysis
# Task: Classify intern feedback as Positive, Neutral, or Negative

import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# Download VADER lexicon (first time only)
nltk.download('vader_lexicon')

# Initialize sentiment analyzer
sia = SentimentIntensityAnalyzer()

# Sample intern feedback data
feedback_list = [
    "The internship was amazing and I learned many new skills.",
    "The mentor was helpful and supportive throughout the program.",
    "The experience was okay, nothing special.",
    "The tasks were confusing and difficult to understand.",
    "I am unhappy with the communication from the team.",
    "The internship provided excellent learning opportunities.",
    "Average experience overall.",
    "The training sessions were very useful and informative.",
    "I faced several issues during the internship.",
    "Everything went smoothly and I enjoyed the experience."
]

print("\nINTERNSHIP FEEDBACK SENTIMENT ANALYSIS")
print("-" * 50)

positive = 0
neutral = 0
negative = 0

for feedback in feedback_list:
    score = sia.polarity_scores(feedback)

    if score['compound'] >= 0.05:
        sentiment = "Positive"
        positive += 1
    elif score['compound'] <= -0.05:
        sentiment = "Negative"
        negative += 1
    else:
        sentiment = "Neutral"
        neutral += 1

    print(f"\nFeedback: {feedback}")
    print(f"Sentiment: {sentiment}")

# Summary Report
print("\n" + "=" * 50)
print("SUMMARY REPORT")
print("=" * 50)

total = len(feedback_list)

print(f"Total Feedback: {total}")
print(f"Positive Feedback: {positive}")
print(f"Neutral Feedback: {neutral}")
print(f"Negative Feedback: {negative}")

print("\nSentiment Percentages:")
print(f"Positive: {(positive/total)*100:.2f}%")
print(f"Neutral: {(neutral/total)*100:.2f}%")
print(f"Negative: {(negative/total)*100:.2f}%")
