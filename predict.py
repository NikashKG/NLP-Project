# ==============================
# 0. IMPORTS + SETTINGS
# ==============================
import streamlit as st
import warnings
warnings.filterwarnings("ignore")

from transformers import logging
logging.set_verbosity_error()

import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

import PyPDF2
from docx import Document


# ==============================
# 1. LOAD MODELS (cached)
# ==============================
@st.cache_resource
def load_models():
    tokenizer_qg = T5Tokenizer.from_pretrained("qg_model")
    model_qg = T5ForConditionalGeneration.from_pretrained("qg_model")

    tokenizer_qa = AutoTokenizer.from_pretrained("distilbert-base-cased-distilled-squad")
    model_qa = AutoModelForQuestionAnswering.from_pretrained("distilbert-base-cased-distilled-squad")

    return tokenizer_qg, model_qg, tokenizer_qa, model_qa


tokenizer_qg, model_qg, tokenizer_qa, model_qa = load_models()


# ==============================
# 2. FILE TEXT EXTRACTION
# ==============================
def extract_text_from_pdf(file):
    text = ""
    reader = PyPDF2.PdfReader(file)
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text() + "\n"
    return text


def extract_text_from_docx(file):
    doc = Document(file)
    return "\n".join([p.text for p in doc.paragraphs])


# ==============================
# 3. TEXT CHUNKING
# ==============================
def split_text(text, chunk_size=200):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]


# ==============================
# 4. QUESTION GENERATION
# ==============================
def generate_question(context):
    prompt = f"""
Generate one important and unique question based on the following context.

Context:
{context}
"""

    inputs = tokenizer_qg(prompt, return_tensors="pt", truncation=True)

    outputs = model_qg.generate(
        **inputs,
        max_length=100,
        do_sample=True,        # 🔥 enables randomness
        temperature=0.9,       # 🔥 more variation
        top_k=50,
        top_p=0.95
    )

    return tokenizer_qg.decode(outputs[0], skip_special_tokens=True)


# ==============================
# 5. ANSWER EXTRACTION
# ==============================
def get_answer(question, context):
    inputs = tokenizer_qa(question, context, return_tensors="pt")

    outputs = model_qa(**inputs)

    start = torch.argmax(outputs.start_logits)
    end = torch.argmax(outputs.end_logits) + 1

    # 🚨 invalid answer cases
    if start == 0 or start >= end:
        return None

    answer = tokenizer_qa.convert_tokens_to_string(
        tokenizer_qa.convert_ids_to_tokens(inputs["input_ids"][0][start:end])
    )

    return answer.strip()

# ==============================
# 6. Q&A GENERATION
# ==============================
def generate_qa(text, num_questions):
    chunks = split_text(text)
    qa_pairs = []
    seen = set()

    attempts = 0
    max_attempts = num_questions * 5   # prevent infinite loop

    while len(qa_pairs) < num_questions and attempts < max_attempts:
        chunk = chunks[attempts % len(chunks)]

        question = generate_question(chunk)

        # skip duplicate questions
        if question in seen:
            attempts += 1
            continue

        answer = get_answer(question, chunk)

        # 🔥 skip bad answers
        if answer is None or answer.lower() in ["", "[cls]"]:
            attempts += 1
            continue

        seen.add(question)
        qa_pairs.append((question, answer))

        attempts += 1

    return qa_pairs

# ==============================
# 7. STREAMLIT UI
# ==============================
st.title("📄 AI Question & Answer Generator")

st.write("Upload a PDF or DOCX file and generate questions with answers.")

file = st.file_uploader("Upload file", type=["pdf", "docx"])
num_questions = st.slider("Number of Questions", 1, 10, 5)


if st.button("Generate Q&A"):
    if file is not None:

        # Extract text
        if file.name.endswith(".pdf"):
            text = extract_text_from_pdf(file)
        else:
            text = extract_text_from_docx(file)

        if not text.strip():
            st.error("Could not extract text from file.")
        else:
            st.success("Text extracted successfully!")

            # Generate Q&A
            with st.spinner("Generating questions..."):
                qa_pairs = generate_qa(text, num_questions)

            # Display results
            for i, (q, a) in enumerate(qa_pairs, 1):
                st.markdown(f"### Q{i}: {q}")
                st.write(f"**Answer:** {a}")

    else:
        st.warning("Please upload a file first.")