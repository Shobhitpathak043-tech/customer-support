
import streamlit as st
import os
import pyaudio

from pathlib import Path
from dotenv import load_dotenv

from agents import CustomerSupportSystem
from voice_assistant import VoiceAssistant


# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="Smart Customer Support",
    page_icon="🎧",
    layout="wide"
)

PDF_FOLDER = Path(
    os.getenv("PDF_FOLDER", "rag/pdfs")
)

PDF_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}

.title {
    text-align: center;
    font-size: 35px;
    font-weight: bold;
    color: #2563eb;
}

.subtitle {
    text-align: center;
    color: gray;
    font-size: 16px;
}

.stButton button {
    border-radius: 10px;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# INITIALIZE SYSTEM
# ==========================================

if "support_system" not in st.session_state:

    with st.spinner("Initializing three agents and RAG system..."):

        st.session_state.support_system = (
            CustomerSupportSystem().initialize()
        )

if "voice_assistant" not in st.session_state:

    st.session_state.voice_assistant = VoiceAssistant()

if "messages" not in st.session_state:

    st.session_state.messages = []


system = st.session_state.support_system
voice = st.session_state.voice_assistant


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="title">🎧 Smart Customer Support</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Three-Agent Chatbot | RAG PDF | Voice Assistant'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("⚙️ Control Panel")

    st.success("Three Agents Initialized")

    st.markdown("### 🤖 Available Agents")

    st.write("1. Query Analyzer Agent")
    st.write("2. RAG Knowledge Agent")
    st.write("3. Resolution Agent")

    st.divider()

    # PDF UPLOAD

    st.subheader("📄 Upload PDF Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Save Uploaded PDFs"):

        if uploaded_files:

            saved_count = 0

            for uploaded_file in uploaded_files:

                file_path = PDF_FOLDER / Path(
                    uploaded_file.name
                ).name

                with open(file_path, "wb") as file:
                    file.write(uploaded_file.getbuffer())

                saved_count += 1

            st.success(
                f"{saved_count} PDF document(s) saved."
            )

            st.info(
                "PDFs saved. RAG indexing must be "
                "connected to your RAGEngine."
            )

        else:

            st.warning("Please select PDF files first.")

    st.divider()

    # RAG MANAGEMENT

    st.subheader("🔍 RAG Management")

    st.info(
        "The PDF indexing function needs to be "
        "connected to the implementation in rag_engine.py."
    )

    # VIEW DOCUMENTS

    st.subheader("📚 Uploaded Documents")

    pdf_files = list(PDF_FOLDER.glob("*.pdf"))

    if pdf_files:

        for pdf in pdf_files:
            st.write("📄", pdf.name)

    else:

        st.info("No PDFs uploaded yet.")

    st.divider()

    # CLEAR CHAT

    if st.button("Clear Chat"):

        st.session_state.messages = []
        st.rerun()

    # CONVERSATION COUNT

    if st.button("View Conversation Count"):

        st.info(
            f"Total messages: "
            f"{len(st.session_state.messages)}"
        )


# ==========================================
# CHAT INTERFACE
# ==========================================

st.subheader("💬 Customer Support Chat")

st.caption(
    "Ask questions about refunds, orders, payments, "
    "company policies and uploaded PDF documents."
)


# DISPLAY EXISTING MESSAGES

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            st.caption(
                f"Category: {message.get('category', 'N/A')} "
                f"| Sentiment: {message.get('sentiment', 'N/A')}"
            )


# ==========================================
# CUSTOMER QUERY PROCESSING
# ==========================================

def process_customer_query(query):

    if not query or not query.strip():
        return None

    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):

        with st.spinner(
            "Three agents are processing your request..."
        ):

            try:

                result = system.process_query(query)

                answer = result["answer"]
                category = result["category"]
                sentiment = result["sentiment"]

                st.markdown(answer)

                st.caption(
                    f"Category: {category} "
                    f"| Sentiment: {sentiment}"
                )

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": answer,

                    "category": category,

                    "sentiment": sentiment

                })

                return answer

            except Exception as e:

                error_message = (
                    f"An error occurred: {str(e)}"
                )

                st.error(error_message)

                return None


# ==========================================
# TEXT INPUT
# ==========================================

customer_query = st.chat_input(
    "Type your customer support question..."
)

if customer_query:

    process_customer_query(customer_query)


# ==========================================
# VOICE ASSISTANT
# ==========================================

st.divider()

st.subheader("🎤 Voice Assistant")

st.write(
    "Click the button and speak into the microphone."
)

col1, col2 = st.columns(2)

with col1:

    if st.button("🎙️ Start Voice Assistant"):

        with st.spinner("Listening to your voice..."):

            query = voice.listen()

        if query:

            latest_response = process_customer_query(query)

            if latest_response:

                voice.speak(latest_response)

                st.rerun()

        else:

            st.warning(
                "Voice not detected. Please try again."
            )


with col2:

    if st.button("🔊 Welcome Message"):

        voice.speak(
            "Welcome to Smart Customer Support. "
            "How can I help you today?"
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    "<center>Communication & Customer Support "
    "| Python 3.12.6 | Three-Agent RAG System</center>",
    unsafe_allow_html=True
)
