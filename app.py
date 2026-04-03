import streamlit as st
import pandas as pd
import pickle

# Load data
matches = pd.read_csv("matches.csv")
deliveries = pd.read_csv("deliveries.csv")

# Load model
model = pickle.load(open("model.pkl", "rb"))
encoder = pickle.load(open("encoder.pkl", "rb"))

st.title("🏏 IPL Analytics Dashboard + Predictor")

# -------------------------------
# 📊 EDA SECTION
# -------------------------------
st.header("📊 Insights")

# Top teams
top_teams = matches['winner'].value_counts().head(5)
st.bar_chart(top_teams)

# Top batsmen
top_batsmen = deliveries.groupby('batter')['batsman_runs'].sum().sort_values(ascending=False).head(5)
st.bar_chart(top_batsmen)

# -------------------------------
# 🤖 PREDICTION SECTION
# -------------------------------
st.header("🤖 Match Winner Prediction")

teams = matches['team1'].unique()

team1 = st.selectbox("Team 1", teams)
team2 = st.selectbox("Team 2", teams)
toss = st.selectbox("Toss Winner", teams)

if st.button("Predict Winner"):
    input_data = [[
        encoder.transform([team1])[0],
        encoder.transform([team2])[0],
        encoder.transform([toss])[0]
    ]]

    pred = model.predict(input_data)[0]

    winner = encoder.inverse_transform([pred])[0]

    st.success(f"🏆 Predicted Winner: {winner}")