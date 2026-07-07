 #Dataset: spam.csv

# Import libraries

import os
import re
import pandas as pd
import pickle
import streamlit as st
import numpy as np

from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Configuration

MODEL = "spam_model.keras"
TOKENIZER = "tokenizer.pkl"

MAX_WORDS = 5000
MAX_LEN = 50

# Clean Text

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9]"," ",text)
    text = re.sub(r"\s+"," ",text)
    return text.strip()

# Train model

def train_model():
    print("Training Dataset...")
    df = pd.read_csv("spam.csv", encoding="latin-1")
    df = df[["v1", "v2"]]
    df.columns = ["label", "text"]

    print(df.head())
    print(df["label"].value_counts())

    # Convert labels into binary values

    df["label"] = df["label"].map({"ham": 0, "spam": 1})

    # Clean SMS

    df["text"] = df["text"].apply(clean_text)
    
    # Tokenizer

    tokenizer = Tokenizer(
        num_words = MAX_WORDS,
        oov_token = "<OOV>"
    )
    tokenizer.fit_on_texts(df["text"])

    sequences = tokenizer.texts_to_sequences(df["text"])

    x = pad_sequences(
        sequences,
        maxlen = MAX_LEN,
        padding = "post"
    )

    y = df["label"]

    print("X shape:", x.shape)

    print("Y shape:", y.shape)

    # Save tokenizer

    with open(TOKENIZER, "wb") as f:
        pickle.dump(tokenizer, f)

    # Train test split

    x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
    )
    
    class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
    )
    class_weights = {
    0: class_weights[0],
    1: class_weights[1]
    }


    # Build model

    model = Sequential()

    # Embedding layer

    model.add(
        Embedding(
            input_dim = MAX_WORDS,
            output_dim = 64,
            input_shape = (MAX_LEN,)
        )
    )

    # Simple RNN layer

    model.add(
        SimpleRNN(
            128,
            activation = "tanh",
            dropout=0.3,
            recurrent_dropout=0.3
        )
    )

    # Hidden layer

    model.add(
        Dense(
            32,
            activation = "relu"
        )
    )

    model.add(
        Dense(
            16,
            activation="relu"
        )
    )

    # Output layer
    
    model.add(
        Dense(
            1,
            activation = "sigmoid"
        )
    )

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    # Train model

    history = model.fit(
        x_train,
        y_train,
        epochs = 30,
        batch_size = 32,
        validation_split = 0.2,
        class_weight = class_weights
    )

    # Save model

    model.save(MODEL)

    # Evaluate

    loss, accuracy = model.evaluate(x_test, y_test)
    print("\nAccuracy:", accuracy)

    # Prediction

    predictions = (
        model.predict(x_test) > 0.5
    ).astype(int)

    print(
        classification_report(
            y_test,
            predictions
        )
    )

    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )

# Prediction

def predict_sms(message):

    model = load_model(MODEL)

    with open(TOKENIZER, "rb") as f:
        tokenizer = pickle.load(f)

    message = clean_text(message)

    sequence = tokenizer.texts_to_sequences([message])

    sequence = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post"
    )

    probability = model.predict(sequence, verbose=0)[0][0]

    if probability > 0.35:
        return "Spam", probability
    else:
        return "Ham", probability
    
if not os.path.exists(MODEL):
    train_model()

# Streamlit UI

st.title("SMS Spam Detection")
st.write("Many to one RNN Example")
message = st.text_area("Enter SMS message:")

if st.button("Predict"):
    prediction, probability = predict_sms(message)
    st.success(prediction)
    st.write(
        "confidence:",
        round(probability * 100, 2),
        "%"
    )