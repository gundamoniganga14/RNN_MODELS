# Named Entity Recognition Frontend with Streamlit

import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

from tensorflow.keras.models import load_model

# --------------------------------------------------
# Load Saved Components
# --------------------------------------------------

MODEL = "ner_model.keras"
TOKENIZER = "tokenizer.pkl"
ENCODER = "label_encoder.pkl"
MAX_LEN = 30

def predict(sentence):
    model = load_model(MODEL)

    with open(TOKENIZER, "rb") as f:
        tokenizer = pickle.load(f)
    with open(ENCODER, "rb") as f:
        encoder = pickle.load(f)

    seq = tokenizer.texts_to_sequences([sentence.split()])
    seq = np.array(seq)
    seq = np.pad(seq, ((0,0),(0,MAX_LEN-len(seq[0]))), 'constant')

    pred = model.predict(seq, verbose=0)
    pred = np.argmax(pred, axis=-1)[0]

    words = sentence.split()
    result = [(word, encoder.inverse_transform([label])[0]) for word, label in zip(words, pred)]
    return result

# --------------------------------------------------
# Streamlit Frontend
# --------------------------------------------------

# Page config
st.set_page_config(page_title="NER Demo", page_icon="📘", layout="wide")

# Custom header
st.markdown(
    "<h1 style='text-align:center; color:teal;'>Named Entity Recognition (NER) with RNN</h1>",
    unsafe_allow_html=True
)

st.write("Enter a sentence below and see how the model tags each word with its entity type.")

# Input box
text = st.text_area("✍️ Enter a Sentence", height=100)

# Prediction button
if st.button("🔍 Predict Entities"):
    if text.strip() == "":
        st.warning("Please enter a sentence.")
    else:
        result = predict(text)

        # Display results in table
        df_result = pd.DataFrame(result, columns=["Word", "Predicted Tag"])
        st.subheader("📊 Prediction Table")
        st.dataframe(df_result, use_container_width=True)

        # Highlight entities inline
        st.subheader("🎨 Highlighted Sentence")
        highlighted_text = ""
        for word, label in result:
            if "PER" in label:
                highlighted_text += f"<span style='color:blue; font-weight:bold'>{word}</span> "
            elif "LOC" in label:
                highlighted_text += f"<span style='color:green; font-weight:bold'>{word}</span> "
            elif "ORG" in label:
                highlighted_text += f"<span style='color:purple; font-weight:bold'>{word}</span> "
            else:
                highlighted_text += f"{word} "
        st.markdown(highlighted_text, unsafe_allow_html=True)

# Sidebar info
st.sidebar.title("ℹ️ About")
st.sidebar.info(
    "This demo uses a Simple RNN in a many-to-many setup to perform Named Entity Recognition. "
    "Entities like **PER (Person)**, **LOC (Location)**, and **ORG (Organization)** are highlighted."
)
