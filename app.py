from pathlib import Path
from io import BytesIO
import streamlit as st
import joblib
import pandas as pd
from pypdf import PdfReader
from docx import Document

st.set_page_config(page_title='Resume Classification AI', page_icon='📄', layout='centered')
st.title('Resume Classification AI')
st.caption('NLP • TF-IDF • Linear SVM')
st.write('Upload a resume or paste its text to identify its technical job category.')
@st.cache_resource
def load_resources():
    from preprocessing import basic_clean, lemmatize_docs
    model = joblib.load(Path(__file__).parent / 'resume_classifier.joblib')
    return model, basic_clean, lemmatize_docs

try:
    model, clean, lemma = load_resources()
except Exception as e:
    st.error(f'Model setup failed: {e}')
    st.info('Export resume_classifier.joblib from the notebook and place it beside app.py. Check dependency versions in requirements.txt.')
    st.stop()
st.sidebar.header('Model information')
st.sidebar.write('Linear SVM with TF-IDF')
st.sidebar.write('Supported categories:')
for category in model.classes_:
    st.sidebar.write('• ' + str(category))
mode = st.radio('Input method', ['Upload resume', 'Paste text'], horizontal=True)
raw = ''
if mode == 'Upload resume':
    f = st.file_uploader('Choose a resume', type=['pdf','docx','txt'])
    if f:
        try:
            if f.size > 10 * 1024 * 1024:
                raise ValueError('Maximum file size is 10 MB.')
            data = BytesIO(f.getvalue())
            if f.name.lower().endswith('.pdf'):
                raw = '\n'.join(page.extract_text() or '' for page in PdfReader(data).pages)
            elif f.name.lower().endswith('.docx'):
                doc = Document(data)
                raw = '\n'.join([p.text for p in doc.paragraphs] + [c.text for t in doc.tables for r in t.rows for c in r.cells])
            else:
                raw = data.getvalue().decode('utf-8-sig', errors='replace')
            if not raw.strip():
                st.warning('No text extracted. Scanned PDFs require OCR before uploading.')
        except Exception as e:
            st.error(f'Unable to read resume: {e}')
else:
    raw = st.text_area('Resume text', height=250)
if st.button('Classify resume', type='primary', disabled=not raw.strip()):
    try:
        processed = lemma([clean(raw)])[0]
        if not processed or model.named_steps['tfidf'].transform([processed]).nnz == 0:
            st.warning('Not enough recognized terms to classify this resume.')
        else:
            label = model.predict([processed])[0]
            st.success(f'Predicted category: {label}')
            scores = model.decision_function([processed])[0]
            table = pd.DataFrame({'Category': model.classes_, 'Decision score': scores}).sort_values('Decision score', ascending=False)
            st.bar_chart(table.set_index('Category'))
            st.dataframe(table, hide_index=True)
            st.caption('Decision scores are not probabilities. The model only recognizes its training categories; use for demonstration, not hiring decisions.')
    except Exception as e:
        st.error(f'Classification failed: {e}')
st.caption('Resume text is processed on the app server. Only upload documents you have permission to use.')
