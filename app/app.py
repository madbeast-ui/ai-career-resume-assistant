import streamlit as st
from services import extract_resume, analyze_resume, TASKS
from rag_engine import answer_question

st.set_page_config(page_title='AI Career & Resume Assistant', page_icon='🎯', layout='wide')
st.title('AI Career & Resume Assistant')
st.caption('Grounded career guidance • Resume review • Job readiness')
with st.sidebar:
    st.header('Workspace')
    mode = st.radio('Choose a tool', ['Career chat', *TASKS])
    st.divider()
    st.caption('Powered by Groq and MiniLM embeddings. AI suggestions require human review.')
    if st.button('Clear session data'):
        for key in list(st.session_state):
            del st.session_state[key]
        st.rerun()

def show_error(error):
    if isinstance(error, ValueError):
        st.error(str(error))
    else:
        st.error(f'Request failed ({type(error).__name__}). Check API configuration, model availability and connection, then retry.')

if mode == 'Career chat':
    st.subheader('Career knowledge assistant')
    st.info('Ask about Python, SQL, AI/ML, interviews or resume guidance. Answers use the local career guide. Each question is processed independently.')
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    def display(message):
        with st.chat_message(message['role']):
            st.markdown(message['content'])
            if message.get('sources'):
                with st.expander('Retrieved references'):
                    for text, score in message['sources']:
                        st.caption(f'Cosine similarity: {score:.3f}')
                        st.text(text)
    for message in st.session_state.messages:
        display(message)
    question = st.chat_input('Ask a career question...', max_chars=2000)
    if question and question.strip():
        user = {'role':'user','content':question}
        st.session_state.messages.append(user)
        display(user)
        try:
            with st.spinner('Retrieving career knowledge...'):
                answer, sources = answer_question(question)
            message = {'role':'assistant','content':answer,'sources':sources}
            st.session_state.messages.append(message)
            display(message)
        except Exception as error:
            show_error(error)
else:
    st.subheader(mode)
    st.warning('Resume and job text are sent to Groq only when you request analysis. Remove personal contact details and confidential information before submitting. The app does not intentionally save resumes to disk.')
    uploaded = st.file_uploader('Upload a text-based PDF resume (optional)', type=['pdf'], key='pdf_'+mode)
    if uploaded and st.button('Extract PDF text'):
        try:
            st.session_state['resume_text'] = extract_resume(uploaded.getvalue())
        except Exception as error:
            show_error(error)
    resume = st.text_area('Review or paste resume text', key='resume_text', height=240, max_chars=18000)
    job = st.text_area('Job description (required for matching and roadmap)', key='job_text', height=160, max_chars=12000)
    consent = st.checkbox('I agree to send the displayed text to Groq for analysis.', key='consent_'+mode)
    if st.button('Generate analysis', type='primary', disabled=not consent):
        st.session_state.pop('result_'+mode, None)
        try:
            with st.spinner('Analyzing your information...'):
                st.session_state['result_'+mode] = (resume, job, analyze_resume(mode, resume, job))
        except Exception as error:
            show_error(error)
    result = st.session_state.get('result_'+mode)
    if result and result[:2] == (resume, job):
        st.markdown(result[2])
        st.download_button('Download report', result[2], file_name='career-report.md', mime='text/markdown')
