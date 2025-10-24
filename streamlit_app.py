import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import joblib

# Set the title of the Streamlit app
st.title("Spam Message Classifier 📧")
st.markdown("Enter a message below to determine if it is spam or ham.")

# --- Load Your Saved Models ---
# The try-except block will handle errors if the files are not found.
try:
    vectorizer = joblib.load('vectorizer.pkl')
    model = joblib.load('model.pkl')
    le = joblib.load('label_encoder.pkl')
except FileNotFoundError:
    st.error("Model files not found. Please ensure 'vectorizer.pkl', 'model.pkl', and 'label_encoder.pkl' are in the same directory.")
    st.stop() # Stop the app if files can't be loaded

# --- Create the User Interface ---
# Create a text area for user input
user_input = st.text_area("Message Text:", placeholder="Type your message here...")

# Create a button to trigger the prediction
if st.button("Analyze Message"):
    if user_input:
        # The prediction pipeline starts when the button is clicked.

        # 1. Vectorize the user input
        # Your trained TfidfVectorizer handles lowercasing, stop words, and punctuation.
        # We pass the raw user input in a list to the .transform() method.
        vectorized_input = vectorizer.transform([user_input])

        # 2. Predict using the trained Naive Bayes model
        # .predict() returns an array (e.g., [1]), so we get the first item.
        prediction_encoded = model.predict(vectorized_input)[0]

        # 3. Decode the prediction using the LabelEncoder
        # .inverse_transform() expects a list, so we wrap the prediction in [].
        prediction_label = le.inverse_transform([prediction_encoded])[0]

        # 4. Display the result
        st.markdown("---")
        st.subheader("Analysis Result")
        if prediction_label == 'spam':
            st.error("🚨 This message is likely SPAM.")
        else:
            st.success("✅ This message seems to be HAM (not spam).")
    else:
        # Show a warning if the user clicks the button without entering text
        st.warning("Please enter a message to analyze.")