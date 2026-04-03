import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Load data
matches = pd.read_csv("matches.csv")

# Select features
df = matches[['team1', 'team2', 'toss_winner', 'winner']].dropna()

# Encode
le = LabelEncoder()

for col in ['team1', 'team2', 'toss_winner', 'winner']:
    df[col] = le.fit_transform(df[col])

# Split
X = df[['team1', 'team2', 'toss_winner']]
y = df['winner']

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Save
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(le, open("encoder.pkl", "wb"))

print("Model trained and saved!")