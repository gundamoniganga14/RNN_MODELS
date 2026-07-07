import streamlit as st
import pickle

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model
model = load_model("rnn_model.h5")

# Load tokenizer
with open("tokenizer.pkl", "rb") as file:
    tokenizer = pickle.load(file)

st.title("One-to-One RNN Sentiment Analysis")

st.write("Enter a sentence below.")

text = st.text_area("Input Text")

if st.button("Predict"):

    sequence = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequence, maxlen=20)

    prediction = model.predict(padded)

    if prediction[0][0] >= 0.5:
        st.success("Positive 😊")
        st.write("Probability:", round(float(prediction[0][0]), 4))
    else:
        st.error("Negative 😞")
        st.write("Probability:", round(float(1-prediction[0][0]), 4))