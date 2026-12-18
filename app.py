import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
from google import genai
from dotenv import load_dotenv
import os
import re

# =====================================================
# CONFIGURATION
# =====================================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-3.5-flash-lite"

st.set_page_config(
    page_title="MEG-KNOW | AI Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)

# =====================================================
# PROFESSIONAL CUSTOM DESIGN
# =====================================================

st.html("""
<style>

.stApp {
    background: #0b1020;
    color: #e5eaf5;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: #f8fafc !important;
    font-weight: 700;
}

p, label {
    color: #cbd5e1;
}

[data-testid="stSidebar"] {
    background: #121a2b;
    border-right: 1px solid #263653;
}

.hero {
    background: linear-gradient(120deg, #172b50, #29245a);
    border: 1px solid #354b78;
    border-radius: 18px;
    padding: 32px;
    margin-bottom: 28px;
}

.hero-brand {
    color: #93c5fd;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 2px;
}

.hero h1 {
    font-size: 38px;
    color: white !important;
    margin-top: 12px;
    margin-bottom: 8px;
}

.hero-subtitle {
    font-size: 18px;
    font-weight: 500;
    color: #d0dcf1;
}

.hero-description {
    color: #cbd5e1;
    font-size: 15px;
}

.metric-card {
    background: #151f33;
    border: 1px solid #2b3b59;
    border-radius: 14px;
    padding: 22px;
    min-height: 110px;
}

.metric-label {
    color: #94a3b8;
    font-size: 13px;
}

.metric-value {
    color: #60a5fa;
    font-size: 26px;
    font-weight: 700;
    margin-top: 8px;
}

.stButton > button {
    background: linear-gradient(100deg, #2563eb, #5145cd);
    color: white;
    border: none;
    border-radius: 9px;
    min-height: 42px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #1d4ed8;
    color: white;
    border: 1px solid #93c5fd;
}

.stTextInput input,
.stTextArea textarea {
    background: #151f33;
    color: white;
    border: 1px solid #354563;
    border-radius: 9px;
}

[data-testid="stFileUploader"] {
    background: #151f33;
    border: 1px dashed #52698f;
    border-radius: 12px;
    padding: 15px;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    border-bottom: 1px solid #293750;
}

.stTabs [data-baseweb="tab"] {
    color: #aebdd2;
    font-weight: 600;
    padding: 12px 18px;
}

.stTabs [aria-selected="true"] {
    color: #60a5fa !important;
}

[data-testid="stExpander"] {
    background: #151f33;
    border: 1px solid #2b3b59;
    border-radius: 10px;
}

hr {
    border-color: #293750;
}
/* Information message styling */
[data-testid="stAlert"] {
    background: #172b50 !important;
    border: 1px solid #354b78 !important;
    color: #e5eaf5 !important;
}

[data-testid="stAlert"] p {
    color: #e5eaf5 !important;
}

footer {
    visibility: hidden;
}

</style>
""")

# =====================================================
# HERO HEADER
# =====================================================

st.html("""
<div class="hero">
    <div class="hero-brand">
        MEGTHIRAN AI PLATFORM
    </div>

    <h1>📚 MEG-KNOW</h1>

    <div class="hero-subtitle">
        Your Intelligent Knowledge Assistant
    </div>

    <p class="hero-description">
        Upload documents. Ask questions. Discover insights.
        Let AI make your knowledge accessible.
    </p>
</div>
""")

# =====================================================
# AI MODEL
# =====================================================

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


# =====================================================
# PDF PROCESSING
# =====================================================

def get_chunks(uploaded_file):

    reader = PdfReader(uploaded_file)

    pages = [
        page.extract_text() or ""
        for page in reader.pages
    ]

    chunks = []

    for page_no, page_text in enumerate(pages, start=1):

        sentences = re.split(
            r'(?<=[.!?])\s+',
            page_text
        )

        for i in range(0, len(sentences), 4):

            content = " ".join(
                sentences[i:i + 4]
            ).strip()

            if content:
                chunks.append({
                    "text": content,
                    "page": page_no
                })

    return pages, chunks


# =====================================================
# SEMANTIC SEARCH
# =====================================================

def search_document(question, chunks):

    if not chunks:
        raise ValueError("No searchable text found.")

    model = load_model()

    embeddings = model.encode(
        [item["text"] for item in chunks],
        convert_to_tensor=True
    )

    query_embedding = model.encode(
        question,
        convert_to_tensor=True
    )

    scores = util.cos_sim(
        query_embedding,
        embeddings
    )[0]

    top = scores.topk(
        k=min(3, len(chunks))
    )

    selected = [
        chunks[i.item()]
        for i in top.indices
    ]

    average = sum(
        score.item()
        for score in top.values
    ) / len(top.values)

    return selected, average


# =====================================================
# GEMINI AI ANSWER
# =====================================================

def generate_answer(client, question, context):

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=(
            "Answer using only the supplied document context. "
            "If the answer is absent, say there is not enough "
            "information. Do not invent facts.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION: {question}"
        )
    )

    return response.text or "No answer was generated."


# =====================================================
# DOCUMENT SUMMARY
# =====================================================

def summarize_document(client, pages):

    text = "\n".join(pages)

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=(
            "Summarize the following document. Include its "
            "main ideas and important points. "
            "Do not add outside facts.\n\n"
            + text[:30000]
        )
    )

    return response.text or "No summary was generated."


# =====================================================
# RESPONSE EVALUATION
# =====================================================

def evaluate_answer(client, question, answer, context):

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=(
            "Compare the answer with the context. Decide "
            "whether its factual claims are supported. "
            "Start with exactly SUPPORTED or NEEDS REVIEW, "
            "followed by a short reason.\n\n"
            f"QUESTION: {question}\n"
            f"CONTEXT: {context}\n"
            f"ANSWER: {answer}"
        )
    )

    return response.text or (
        "NEEDS REVIEW - No evaluation returned."
    )


# =====================================================
# AI AGENT
# =====================================================

def choose_tool(client, request):

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=(
            "Choose exactly ONE tool for the user's request.\n"
            "SEARCH = find information in the PDF.\n"
            "SUMMARIZE = summarize the whole PDF.\n"
            "PAGE = show a particular PDF page.\n"
            "Reply with only SEARCH, SUMMARIZE or PAGE.\n\n"
            f"USER REQUEST: {request}"
        )
    )

    choice = (response.text or "").strip().upper()

    if "SUMMARIZE" in choice:
        return "SUMMARIZE"

    if "PAGE" in choice:
        return "PAGE"

    return "SEARCH"


# =====================================================
# SESSION STATE
# =====================================================

if "answer_data" not in st.session_state:
    st.session_state.answer_data = None

if "agent_data" not in st.session_state:
    st.session_state.agent_data = None

if "pdf_id" not in st.session_state:
    st.session_state.pdf_id = None


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("📂 Workspace")

    st.write("Upload your document to begin.")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    st.divider()

    st.markdown("### ✨ Capabilities")

    st.write("🔍 Semantic document search")
    st.write("💬 AI question answering")
    st.write("📝 Document summarization")
    st.write("🤖 Intelligent AI Agent")
    st.write("📊 Response evaluation")

    st.divider()

    st.caption("MEG-KNOW | AI Knowledge Assistant")


# =====================================================
# MAIN WORKSPACE
# =====================================================

if uploaded_file:

    current_pdf_id = (
        uploaded_file.name,
        uploaded_file.size
    )

    if st.session_state.pdf_id != current_pdf_id:

        st.session_state.answer_data = None
        st.session_state.agent_data = None
        st.session_state.pdf_id = current_pdf_id

    try:

        with st.spinner("Processing your PDF..."):

            pages, chunks = get_chunks(uploaded_file)

    except Exception as error:

        st.error(f"Could not process PDF: {error}")
        st.stop()

    if not chunks:

        st.error("No readable text found in this PDF.")
        st.stop()

    if not API_KEY:

        st.error("API key not found. Check your .env file.")
        st.stop()

    try:

        client = genai.Client(api_key=API_KEY)

    except Exception as error:

        st.error(f"Could not initialize AI: {error}")
        st.stop()

    st.success(
        f"Document ready: {uploaded_file.name}"
    )

    # -------------------------------------------------
    # DASHBOARD METRICS
    # -------------------------------------------------

    st.markdown("### 📊 Document Overview")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.html(f"""
        <div class="metric-card">
            <div class="metric-label">Total Pages</div>
            <div class="metric-value">{len(pages)}</div>
        </div>
        """)

    with col2:

        st.html(f"""
        <div class="metric-card">
            <div class="metric-label">Text Chunks</div>
            <div class="metric-value">{len(chunks)}</div>
        </div>
        """)

    with col3:

        st.html("""
        <div class="metric-card">
            <div class="metric-label">AI Model</div>
            <div class="metric-value">Gemini</div>
        </div>
        """)

    st.divider()

    # -------------------------------------------------
    # TABS
    # -------------------------------------------------

    tab1, tab2 = st.tabs([
        "🔍 Ask Your Document",
        "🤖 AI Agent"
    ])

    # =================================================
    # TAB 1 - RAG QUESTION ANSWERING
    # =================================================

    with tab1:

        st.markdown("### 💬 Chat with your PDF")

        st.write(
            "Ask questions and receive answers based "
            "on the uploaded document."
        )

        question = st.text_input(
            "Your Question",
            placeholder="Example: What are the main topics?"
        )

        if st.button(
            "Generate Answer",
            key="generate_answer"
        ):

            if not question.strip():

                st.warning("Please enter a question.")

            else:

                try:

                    with st.spinner(
                        "Searching and generating answer..."
                    ):

                        selected, average = search_document(
                            question,
                            chunks
                        )

                        context = "\n".join(
                            f"Page {item['page']}: {item['text']}"
                            for item in selected
                        )

                        answer = generate_answer(
                            client,
                            question,
                            context
                        )

                        evaluation = evaluate_answer(
                            client,
                            question,
                            answer,
                            context
                        )

                        source_pages = sorted(set(
                            item["page"]
                            for item in selected
                        ))

                        st.session_state.answer_data = {
                            "question": question,
                            "answer": answer,
                            "evaluation": evaluation,
                            "pages": source_pages,
                            "average": average,
                            "passages": selected
                        }

                except Exception as error:

                    st.error(f"Error: {error}")

        if st.session_state.answer_data:

            data = st.session_state.answer_data

            st.divider()

            st.markdown("### 💡 AI Answer")

            st.write(data["answer"])

            st.markdown("### 📄 Source References")

            st.write(
                "Page numbers: "
                + ", ".join(map(str, data["pages"]))
            )

            st.markdown("### 📊 Response Evaluation")

            st.write(data["evaluation"])

            st.metric(
                "Average Retrieval Similarity",
                f"{data['average']:.2f}"
            )

            with st.expander("View Retrieved Passages"):

                for item in data["passages"]:

                    st.write(item["text"])

                    st.caption(
                        f"Source: Page {item['page']}"
                    )

                    st.divider()

    # =================================================
    # TAB 2 - AI AGENT
    # =================================================

    with tab2:

        st.markdown("### 🤖 MEG-KNOW AI Agent")

        st.write(
            "Give an instruction. The AI Agent selects "
            "a suitable tool and executes it."
        )

        request = st.text_input(
            "Agent Instruction",
            placeholder="Example: Summarize my PDF",
            key="agent_request"
        )

        if st.button(
            "Run AI Agent",
            key="run_agent"
        ):

            if not request.strip():

                st.warning("Please enter an instruction.")

            else:

                try:

                    with st.spinner(
                        "AI Agent is selecting a tool..."
                    ):

                        tool = choose_tool(
                            client,
                            request
                        )

                    if tool == "SUMMARIZE":

                        with st.spinner(
                            "Summarizing document..."
                        ):

                            result = summarize_document(
                                client,
                                pages
                            )

                        st.session_state.agent_data = {
                            "tool": tool,
                            "result": result
                        }

                    elif tool == "PAGE":

                        match = re.search(
                            r'\b(?:page|pg)\s*(\d+)\b',
                            request,
                            re.IGNORECASE
                        )

                        if not match:

                            st.warning(
                                "Please mention a page number. "
                                "Example: Show me page 5."
                            )

                        else:

                            page_no = int(match.group(1))

                            if 1 <= page_no <= len(pages):

                                st.session_state.agent_data = {
                                    "tool": tool,
                                    "result": pages[page_no - 1],
                                    "page": page_no
                                }

                            else:

                                st.warning(
                                    "That page number does not exist."
                                )

                    else:

                        with st.spinner(
                            "Searching document..."
                        ):

                            selected, average = search_document(
                                request,
                                chunks
                            )

                            context = "\n".join(
                                f"Page {item['page']}: {item['text']}"
                                for item in selected
                            )

                            result = generate_answer(
                                client,
                                request,
                                context
                            )

                            source_pages = sorted(set(
                                item["page"]
                                for item in selected
                            ))

                        st.session_state.agent_data = {
                            "tool": tool,
                            "result": result,
                            "pages": source_pages,
                            "average": average
                        }

                except Exception as error:

                    st.error(f"Agent error: {error}")

        if st.session_state.agent_data:

            data = st.session_state.agent_data

            st.divider()

            st.markdown("### ⚙️ Agent Result")

            st.html(f"""
<div style="
    background: #172b50;
    border: 1px solid #354b78;
    border-radius: 10px;
    padding: 14px 18px;
    color: #e5eaf5;
    margin-bottom: 15px;
">
    <strong style="color:#93c5fd;">
        ⚙️ Selected Tool:
    </strong>
    <span style="color:#ffffff;">
        {data['tool']}
    </span>
</div>
""")

            if data["tool"] == "PAGE":

                st.caption(
                    f"Page {data['page']}"
                )

            st.write(data["result"])

            if "pages" in data:

                st.caption(
                    "Source pages: "
                    + ", ".join(map(str, data["pages"]))
                )

            if "average" in data:

                st.metric(
                    "Retrieval Similarity",
                    f"{data['average']:.2f}"
                )


# =====================================================
# WELCOME SCREEN
# =====================================================

else:

    st.html("""
<div style="
    background: linear-gradient(120deg, #172b50, #202c50);
    border: 1px solid #354b78;
    border-radius: 12px;
    padding: 22px;
    color: #e5eaf5;
    font-size: 16px;
    margin-bottom: 25px;
">
    📄 Upload a PDF using the sidebar to start exploring
    your documents with AI.
</div>
""")

    st.markdown("### 🚀 How it works")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("#### 1. Upload")

        st.write("Upload your PDF document.")

    with col2:

        st.markdown("#### 2. Explore")

        st.write("Ask questions or request a summary.")

    with col3:

        st.markdown("#### 3. Discover")

        st.write(
            "Get AI-powered insights and source references."
        )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "MEG-KNOW | Intelligent Document Understanding | Powered by AI"
)