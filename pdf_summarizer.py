import os
import streamlit as st
import PyPDF2
import pytesseract
from pdf2image import convert_from_bytes
import re
import string
import io
import google.generativeai as genai
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

# ===========================
# CONFIGURATION
# ===========================
# Get Gemini API Key from Streamlit secrets or environment variable
GEMENI_KEY = st.secrets.get("GEMENI_KEY", os.getenv("GEMENI_KEY"))

if not GEMENI_KEY:
    st.error("❌ GEMENI_KEY not found! Please add it to Streamlit Secrets.")
else:
    genai.configure(api_key=GEMENI_KEY)
    model = genai.GenerativeModel("gemini-1.5-flash")

# ===========================
# FUNCTIONS
# ===========================
def extract_text_from_pdf(file):
    """Extract text from a PDF, fallback to OCR if no text is found."""
    try:
        pdf_reader = PyPDF2.PdfReader(file)
        text = "".join(page.extract_text() or "" for page in pdf_reader.pages)
        if text.strip():
            return text
        raise ValueError("No text found, using OCR fallback...")
    except Exception:
        file.seek(0)
        images = convert_from_bytes(file.read())
        return "".join(pytesseract.image_to_string(img) for img in images)

def clean_text(text):
    """Clean and normalize text."""
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(\w+)-\s+(\w+)", r"\1\2", text)
    text = "".join(ch for ch in text if ch in string.printable)
    return text.strip()

def chunk_text(text, max_words=500):
    words = text.split()
    return [" ".join(words[i:i+max_words]) for i in range(0, len(words), max_words)]

def summarize_with_gemini(text):
    response = model.generate_content(f"Summarize the following text concisely:\n\n{text}")
    return response.text.strip()

def summarize_full_text_with_gemini(text, chunk_size=500):
    chunks = chunk_text(text, max_words=chunk_size)
    summaries = []
    for i, chunk in enumerate(chunks):
        st.info(f"📑 Summarizing chunk {i+1}/{len(chunks)}...")
        summaries.append(summarize_with_gemini(chunk))
    return " ".join(summaries)

def generate_questions_with_gemini(summary, max_questions=10):
    prompt = f"Generate up to {max_questions} clear and relevant questions from the following summary:\n\n{summary}"
    response = model.generate_content(prompt)
    return [q.strip("-• ") for q in response.text.strip().split("\n") if q.strip()]

def answer_question_with_gemini(question, context):
    prompt = f"""
    Answer the question below using ONLY the provided context.
    If the context does not contain the answer, reply exactly: 'I cannot answer this question.'

    Context:
    {context}

    Question:
    {question}
    """
    response = model.generate_content(prompt)
    return response.text.strip()

def save_summary_and_questions(summary, questions, filename="PDF_Summary_and_Questions.pdf"):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer)
    styles = getSampleStyleSheet()
    elements = [
        Paragraph("📄 Summary", styles["Title"]),
        Spacer(1, 12),
        Paragraph(summary, styles["Normal"]),
        Spacer(1, 24),
        Paragraph("❓ Generated Questions", styles["Title"]),
        Spacer(1, 12)
    ]
    for q in questions:
        elements.append(Paragraph(f"- {q}", styles["Normal"]))
        elements.append(Spacer(1, 6))

    doc.build(elements)
    buffer.seek(0)
    return buffer

# ===========================
# STREAMLIT UI
# ===========================
st.title("📚 PDF Summarizer & Q&A with Gemini")
st.write("Upload a PDF, get a summary, generate questions, and ask about its content.")

uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file and GEMENI_KEY:
    with st.spinner("📥 Extracting and cleaning text..."):
        raw_text = extract_text_from_pdf(uploaded_file)
        cleaned_text = clean_text(raw_text)

    with st.spinner("✨ Summarizing with Gemini..."):
        full_summary = summarize_full_text_with_gemini(cleaned_text)

    with st.spinner("❓ Generating questions..."):
        questions = generate_questions_with_gemini(full_summary)

    st.subheader("📄 Summary")
    st.write(full_summary)

    st.subheader("❓ Generated Questions")
    for q in questions:
        st.markdown(f"- {q}")

    pdf_buffer = save_summary_and_questions(full_summary, questions)
    st.download_button("📥 Download Summary & Questions (PDF)",
                       data=pdf_buffer,
                       file_name="PDF_Summary_and_Questions.pdf",
                       mime="application/pdf")

    st.subheader("💬 Ask a Question about the PDF")
    user_question = st.text_input("Enter your question:")
    if user_question:
        with st.spinner("🔎 Finding answer..."):
            answer = answer_question_with_gemini(user_question, cleaned_text)
        st.success(f"**🤖 Answer:** {answer}")
