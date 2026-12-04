import streamlit as st 
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader 
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_community.embeddings import HuggingFaceEmbeddings 
from langchain_community.vectorstores import Chroma 
from langchain_core.documents import Document 
from langchain_ollama import OllamaLLM 
import tempfile 
import whisper 
import os 
import uuid 
import pytesseract 
from PIL import Image
import torch
import ollama
import base64
# Set Tesseract path
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def get_img_as_base64(file):
    with open(file, "rb") as f:
        return base64.b64encode(f.read()).decode()

img=get_img_as_base64("bg.jpg") if os.path.exists("bg.jpg") else ""
css_temp="""
<style>
     .stApp{
     background-image: url("data:image/jpeg;base64,PLACEHOLDER");
     background-size: cover;
     background-position: center;
     background-repeat: no-repeat;
     background-attachment: fixed;
     background-color: transparent !important;
     }
</style>
"""
css=css_temp.replace("PLACEHOLDER",img)
if img:
    st.markdown(css, unsafe_allow_html=True)

st.markdown("""
<style> 

[data-testid="stHeader"] {
background-color: transparent !important;
background:transparent !important;
}
/* Panels: file uploader, input, dropdown */
[data-testid="stTextInput"],
[data-testid="stMultiSelect"],
[data-testid="stFileUploader"] {
    background: rgba(15, 16, 48, 0.78);
    backdrop-filter: blur(8px);
    border: 1.5px solid #818cf8;
    border-radius: 14px;
    padding: 14px 16px 16px 16px;
    box-shadow: 0 0 14px rgba(129, 140, 248, 0.35);
    transition: border-color .2s, box-shadow .2s;
}
[data-testid="stTextInput"]:hover,
[data-testid="stMultiSelect"]:hover,
[data-testid="stFileUploader"]:hover {
    border-color: #38bdf8;
    box-shadow: 0 0 18px rgba(56, 189, 248, 0.45);
}

/* Labels */
[data-testid="stWidgetLabel"] p {
    color: #e0e7ff;
    padding: 0 0 8px 2px;
    font-weight: 500;
}

/* Text input box */
[data-testid="stTextInput"] input {
    background: rgba(10, 11, 35, 0.9);
    color: #f8fafc;
    border: 1.5px solid #a78bfa;
    border-radius: 10px;
    padding: 12px 14px;
}
[data-testid="stTextInput"] input:focus {
    border-color: #38bdf8;
    box-shadow: 0 0 10px rgba(56, 189, 248, 0.5);
}
[data-testid="stTextInput"] input::placeholder {
    color: #a5b4fc;
}

/* Uploader inner zone and helper text */
[data-testid="stFileUploader"] section {
    border: none;
    background: transparent;
}
[data-testid="stFileUploader"] small,
[data-testid="stFileUploaderDropzoneInstructions"] span {
    color: #a5b4fc;
}

/* Success message */
[data-testid="stAlert"] {
    background: rgba(6, 40, 40, 0.85);
    border: 1px solid rgba(110, 231, 183, 0.5);
    border-radius: 12px;
}
[data-testid="stAlert"] p {
    color: #6ee7b7 !important;
    font-weight: 600;
}

/* Buttons */
.stButton > button, [data-testid="stFileUploader"] button {
    background: linear-gradient(90deg, #6366f1, #a855f7, #ec4899);
    color: #ffffff;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: 600;
    box-shadow: 0 0 14px rgba(168, 85, 247, 0.45);
}
.stButton > button:hover {
    filter: brightness(1.12);
}

/* ---------- SIDEBAR ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(12, 13, 40, 0.92), rgba(30, 20, 70, 0.92));
    backdrop-filter: blur(10px);
    border-right: 1.5px solid #818cf8;
    box-shadow: 4px 0 18px rgba(129, 140, 248, 0.25);
}
[data-testid="stSidebar"] * {
    color: #e0e7ff;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #f8fafc;
}
/* collapse arrow icon */
[data-testid="stSidebarCollapseButton"] svg {
    color: #a5b4fc;
}

/* ---------- SELECTBOX ---------- */
/* outer panel */
[data-testid="stSelectbox"] {
    background: rgba(15, 16, 48, 0.78);
    border: 1.5px solid #818cf8;
    border-radius: 14px;
    padding: 14px 16px 16px 16px;
    box-shadow: 0 0 14px rgba(129, 140, 248, 0.35);
}
[data-testid="stSelectbox"]:hover {
    border-color: #38bdf8;
    box-shadow: 0 0 18px rgba(56, 189, 248, 0.45);
}
/* the clickable select box */
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background: rgba(10, 11, 35, 0.9);
    border: 1.5px solid #a78bfa;
    border-radius: 10px;
    color: #f8fafc;
    min-height: 48px !important;
    height: auto !important;
    padding: 0 10px !important;      /* no vertical padding, so nothing gets squeezed */
    display: flex;
    align-items: center;             /* centres the text vertically */
}

/* the text inside it */
[data-testid="stSelectbox"] [data-baseweb="select"] > div > div {
    overflow: visible !important;
    line-height: 1.5 !important;
    padding: 0 !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] span,
[data-testid="stSelectbox"] [data-baseweb="select"] div[value] {
    color: #f8fafc !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
    border-color: #38bdf8;
    box-shadow: 0 0 10px rgba(56, 189, 248, 0.5);
}
[data-testid="stSelectbox"] svg {
    color: #a5b4fc;
}

/* ---------- DROPDOWN MENU (opens in a separate layer) ---------- */
[data-baseweb="popover"] ul[role="listbox"],
[data-baseweb="popover"] [data-baseweb="menu"] {
    background: #14153a;
    border: 1.5px solid #818cf8;
    border-radius: 12px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.5);
}
[data-baseweb="popover"] li {
    color: #e0e7ff;
}
[data-baseweb="popover"] li:hover,
[data-baseweb="popover"] li[aria-selected="true"] {
    background: rgba(99, 102, 241, 0.35);
    color: #ffffff;
}
</style>
""", unsafe_allow_html=True)
# --- Resource Caching ---
@st.cache_resource 
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-mpnet-base-v2',
        model_kwargs={'device': 'cpu'}
    )

@st.cache_resource 
def load_llm():
    return OllamaLLM(model='llama3.2', num_ctx=8192)

@st.cache_resource 
def load_whisper():
    return whisper.load_model('tiny', download_root='./whisper_models')

embeddings = load_embeddings() 
llm = load_llm() 
model = load_whisper()

st.title('GyanSync')

# Initialize session state keys safely
if 'vectorstores' not in st.session_state:
    st.session_state['vectorstores'] = None
if 'full_context_text' not in st.session_state:
    st.session_state['full_context_text'] = ""
if 'processed_file' not in st.session_state:
    st.session_state['processed_file'] =[]
if 'file_names' not in st.session_state:
    st.session_state['file_names'] = []

upload_file = st.file_uploader(label="",type=['pdf', 'docx', 'mp3', 'jpeg', 'jpg', 'png'], accept_multiple_files=True)
if upload_file:
    _names = [f.name for f in upload_file]
    if len(_names) != len(set(_names)):
        st.error("Duplicate file names detected. Please rename or remove the duplicates.")
        st.stop()
image_strategies = {}
if upload_file:
    image_files = [f for f in upload_file if f.name.split('.')[-1].lower() in ['jpeg', 'jpg', 'png']]
    if image_files:
        for img in image_files:
            col1, col2 = st.columns(2)
            with col1:
                st.text(f"📄 {img.name}")
            with col2:
                # Store the setting mapped uniquely to this file name
                image_strategies[img.name] = st.selectbox(
                    f"OCR Strategy for {img.name}",
                    ['Printed/Typed', 'Handwritten'],
                    key=f"ocr_select_{img.name}",
                    label_visibility="collapsed"
                )

# --- File Processing Block ---
# FIX 1: file_uploader returns [] (not None) when empty, so check truthiness instead
if upload_file:
    # Only process if it's a new file
    files_names=[file.name for file in upload_file]
    current_state_signature = str(files_names) + "_" + str(image_strategies)
    if st.session_state['processed_file'] != current_state_signature:
        with st.spinner('Processing file and extracting content...'):
            all_docs = []
            vectorstores=None
            for file in upload_file:
                file_ext = file.name.split('.')[-1].lower()
                with tempfile.NamedTemporaryFile(delete=False, suffix=f'.{file_ext}') as fp:
                    fp.write(file.getvalue())
                    temp_path = fp.name
                
                text_path = None
                doc = []
        
                try:
                    if file_ext == 'pdf':
                        loader = PyPDFLoader(temp_path)
                        doc = loader.load()
                    elif file_ext == 'docx':
                        loader = Docx2txtLoader(temp_path)
                        doc = loader.load()
                    elif file_ext == 'mp3':
                        result = model.transcribe(temp_path, fp16=False)
                        text = result['text']
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.txt', mode='w', encoding='utf-8') as f:
                            f.write(text)
                            text_path = f.name
                        loader = TextLoader(text_path, encoding='utf-8')
                        doc = loader.load()
                    elif file_ext in ['jpeg', 'jpg', 'png']:
                        image_type=image_strategies.get(file.name,'Printed/Typed')
                        if image_type == 'Printed/Typed':
                            image = Image.open(temp_path)
                            extracted_text = pytesseract.image_to_string(image)
                            if not extracted_text.strip():
                                st.warning(f"No readable text found in {file.name}; skipping it.")
                                continue
                            doc = [Document(page_content=extracted_text)]
                        elif image_type=='Handwritten':
                            IMAGE_PATH = temp_path
                            MODEL = "qwen2.5vl:3b"

                            response = ollama.chat(
                                model=MODEL,
                                messages=[{
                                    "role": "user",
                                    "content": (
                                        "Transcribe all the handwritten text on this page exactly as written. "
                                        "Preserve line breaks. Write [illegible] for words you cannot read. "
                                        "Output only the transcription."
                                    ),
                                    "images": [IMAGE_PATH],
                                }],
                                options={"temperature": 0, "num_predict": 2000},
                            )
                            text = response["message"]["content"]
                            with tempfile.NamedTemporaryFile(delete=False, suffix='.txt', mode='w', encoding='utf-8') as f:
                                f.write(text)
                                text_path = f.name
                            loader = TextLoader(text_path, encoding='utf-8')
                            doc = loader.load()
                    else:
                        st.error('Unsupported file type.')
                        st.stop()
                    # FIX 2: tag every chunk with its real filename (not the temp path)
                    for d in doc:
                        d.metadata['source'] = file.name
                    all_docs.extend(doc)  # Append the current document to the list of all documents
                    
                except Exception as e:
                    st.error(f"An error occurred during file processing: {e}")
                    st.stop()
                finally:
                    # Cleanup temp files safely
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                    if text_path and os.path.exists(text_path):
                        os.remove(text_path)

            # --- Text Splitting & Vectorization ---
            text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000, 
                        chunk_overlap=30, 
                        separators=["\n\n", "\n", " ", ""]
                    )
            chunks = text_splitter.split_documents(all_docs)
            if not chunks:
                st.error("No readable text could be extracted from the uploaded files.")
                st.stop()
            coll_name = f'collection_{uuid.uuid4().hex}'
            old_store = st.session_state.get('vectorstores')
            if old_store is not None:
                try:
                    old_store.delete_collection()
                except Exception:
                    pass
            vectorstores = Chroma.from_documents(chunks, embeddings, collection_name=coll_name)
            entire_file_text = "\n\n".join([d.page_content for d in all_docs])
            st.session_state['full_context_text'] = entire_file_text
            st.session_state['vectorstores'] = vectorstores
            st.session_state['processed_file'] = current_state_signature
            st.session_state['file_names'] = files_names
            st.success("File processed successfully!")
else:
    # Files were removed (or none uploaded yet) -> clear stale state
    _old = st.session_state.get('vectorstores')
    if _old is not None:
        try:
            _old.delete_collection()
        except Exception:
            pass
    st.session_state['vectorstores'] = None
    st.session_state['full_context_text'] = ""
    st.session_state['processed_file'] = []
    st.session_state['file_names'] = []

# --- Retrieval helper: searches only the selected files and labels each chunk with its source ---
def retrieve(query, selected_files, k=4):
    flt = {"source": {"$in": selected_files}} if selected_files else None
    results = st.session_state['vectorstores'].max_marginal_relevance_search(
        query, k=k, fetch_k=20, filter=flt
    )
    if not results:
        return "No relevant content found."
    return "\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}"
        for d in results
    )

# --- Query & Interface Block ---
# Keep this outside the file-uploader conditional check so it persists on rerun
if st.session_state['vectorstores'] is not None:
    st.divider()

    query = st.text_input('Type your query (e.g., "What is this file about?" or "quiz, 5,Tell me about olympics"):')
    with st.sidebar:
        selected = st.multiselect("Selected Files to Search", st.session_state['file_names'], default=st.session_state['file_names'])
    if st.button('Response'):
        if not query.strip():
            st.warning("Please enter a valid query.")

        elif not selected:
            st.warning("Select at least one file.")
        
        # Check for Quiz Command
        elif query.split(",")[0].lower().strip() == 'quiz':
            parts = [p.strip() for p in query.split(",", 2)]  # maxsplit=2 keeps commas inside the topic
            if len(parts) < 3 or not parts[1].isdigit() or not parts[2]:
                st.warning('Use the format: quiz, 5, your topic')
            else:
                num_questions = int(parts[1])
                query = parts[2].lower()  # Reset query to the topic
                with st.spinner('Searching documents...'):
                    context = retrieve(query, selected, k=max(4, num_questions))
                with st.spinner(f'Generating {num_questions} quiz questions...'):
                    prompt = f"""
                    You are an educational quiz generator that outputs raw text without any conversational filler.
                    [TASK] Generate a multiple-choice quiz based ONLY on the facts directly stated in the Provided Context.
                    [QUIZ PARAMETERS] * Number of Questions: {num_questions} * Options per Question: Exactly 4 (a, b, c, d)
                    * Correct Answers: Exactly 1 per question, strictly verified by the text.
                    [CONTEXT]: {context}
                    [OUTPUT FORMAT]: Print questions immediately using this format:
                    1. [Question text]
                    a) [Option 1]
                    b) [Option 2]
                    c) [Option 3]
                    d) [Option 4]
                    After all questions, print "Answer Key:" followed by the correct letter for each question number.
                    """
                    response = llm.invoke(prompt)
                    st.subheader('Generated Quiz')
                    st.text(response)
                
        # Standard Document QA (RAG)
        else:
            with st.spinner('Searching documents...'):
                # Similarity Search
                context = retrieve(query, selected, k=4)
            with st.spinner('Generating answer...'):
                
                prompt = f"""
                You are a helpful assistant. The context below contains excerpts from one or more files,
                each labelled with its source. Use only the excerpts relevant to the question, and mention
                the file name when it matters.
                If you don't know the answer, just say that you don't know. 
                The answers must be between 3 to 6 sentences long.
                
                Context:
                {context}

                Question: {query}
                """
                response = llm.invoke(prompt)
                st.subheader('RESULT')
                st.write(response)