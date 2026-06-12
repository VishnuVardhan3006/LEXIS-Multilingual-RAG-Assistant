import streamlit as st
import time

from src.rag_pipeline import RAGPipeline


st.set_page_config(
    page_title="LEXIS",
    layout="wide"
)

st.title("🤖 LEXIS")
st.subheader(
    "Multilingual AI Assistant using RAG"
)

# -----------------------------
# Session State
# -----------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag" not in st.session_state:
    st.session_state.rag = RAGPipeline()

# -----------------------------
# Sidebar
# -----------------------------

st.sidebar.title("⚙ Settings")

selected_model = st.sidebar.selectbox(
    "Select LLM",
    [
        "Qwen",
        "Llama",
        "Mistral"
    ]
)

# Update selected model
st.session_state.rag.llm.set_model(
    selected_model
)

st.sidebar.success(
    f"Current Model: {selected_model}"
)

# Clear chat button
if st.sidebar.button(
    "Clear Chat"
):

    st.session_state.messages = []

    if hasattr(
        st.session_state.rag,
        "chat_history"
    ):
        st.session_state.rag.chat_history = []

    st.rerun()

# -----------------------------
# Upload PDF
# -----------------------------

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file:

    pdf_path = uploaded_file.name

    with open(
        pdf_path,
        "wb"
    ) as f:

        f.write(
            uploaded_file.getbuffer()
        )

    if st.button(
        "Process Document"
    ):

        with st.spinner(
            "Processing Document..."
        ):

            st.session_state.rag.process_document(
                pdf_path
            )

        st.success(
            "Document Processed Successfully"
        )

# -----------------------------
# Display Previous Messages
# -----------------------------

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

# -----------------------------
# Chat Input
# -----------------------------

query = st.chat_input(
    "Ask your question..."
)

if query:

    # Safety Check
    if st.session_state.rag.retriever is None:

        st.error(
            "Please upload and process a PDF first."
        )

        st.stop()

    # -------------------------
    # User Message
    # -------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message(
        "user"
    ):

        st.markdown(
            query
        )

    # -------------------------
    # Assistant Message
    # -------------------------

    with st.chat_message(
        "assistant"
    ):

        with st.spinner(
            "Thinking..."
        ):

            start_time = time.time()

            result = (
                st.session_state.rag.ask(
                    query
                )
            )

            end_time = time.time()

            response_time = round(
                end_time - start_time,
                2
            )

            answer = result["answer"]
            sources = result["sources"]

            st.markdown(
                answer
            )

            # Retrieved Sources
            with st.expander(
                "📚 Retrieved Sources"
            ):

                for i, source in enumerate(
                    sources,
                    start=1
                ):

                    st.write(
                        f"Chunk {i}"
                    )

                    st.info(
                        source
                    )

            # Response Time
            st.info(
                f"⏱ Response Time: {response_time} sec"
            )

    # Save Assistant Response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )