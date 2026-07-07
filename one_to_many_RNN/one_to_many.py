import streamlit as st

st.set_page_config(page_title="One-to-Many RNN Demo")

st.title("One-to-Many RNN Demo")
st.write("Enter one word and generate a sequence.")

# One input → Many outputs
data = {
    "hello": "Hello! How are you today?",
    "cat": "The cat is sleeping on the sofa.",
    "dog": "The dog is playing in the park.",
    "sun": "The sun rises in the east.",
    "book": "The book contains many interesting stories.",
    "india": "India is a beautiful country with rich culture.",
    "python": "Python is an easy programming language to learn."
}

word = st.text_input("Enter a word")

if st.button("Generate"):
    if word.strip() == "":
        st.warning("Please enter a word.")
    else:
        result = data.get(word.lower())

        if result:
            st.success("Generated Sequence")
            st.write(result)
        else:
            st.error("Word not found!")