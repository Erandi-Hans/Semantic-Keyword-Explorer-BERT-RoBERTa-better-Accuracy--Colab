import streamlit as st
from keybert import KeyBERT
import PyPDF2
import pandas as pd
import time


st.set_page_config(page_title="Comprehensive Keyword Extractor", layout="centered")

st.title("Comprehensive Keyword Extractor")
st.write("Upload a PDF to extract significant semantic keywords using RoBERTa NLP model.")


@st.cache_resource
def load_model():
    
    return KeyBERT(model='all-distilroberta-v1')

kw_model = load_model()


def extract_text_from_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text


uploaded_file = st.file_uploader("Choose PDF", type=['pdf'])

if uploaded_file is not None:
   
    with st.spinner("Processing document and extracting keywords..."):
        start_time = time.time()
        
       
        text_content = extract_text_from_pdf(uploaded_file)
        
        
        keywords = kw_model.extract_keywords(
            text_content, 
            keyphrase_ngram_range=(1, 1), 
            stop_words='english', 
            top_n=20
        )
        
        end_time = time.time()
        duration = round(end_time - start_time, 2)

    
    st.subheader(f"Extracted Results ({len(keywords)} Keywords)")
    st.write(f"Extraction completed in {duration} seconds.")

   
    df = pd.DataFrame(keywords, columns=['Keyword', 'Score'])
    
    
    st.table(df)

   
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Keywords as CSV",
        data=csv,
        file_name='extracted_keywords.csv',
        mime='text/csv',
    )
