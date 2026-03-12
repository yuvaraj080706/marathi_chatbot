import streamlit as st
from inference import generate_reply

st.title("Marathi AI Chatbot")

user_input = st.text_input("Ask something")

if st.button("Send"):

    if user_input:
        response = generate_reply(user_input)
        print("Bot:", response)
        st.write("Bot:", response)