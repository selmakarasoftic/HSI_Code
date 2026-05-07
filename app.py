
import streamlit as st
import joblib
import numpy as np

MODEL_PATH = 'outputs/final_sentiment_model.joblib'

st.set_page_config(page_title='Movie Review Sentiment Decision Support', layout='centered')
st.title('Movie Review Sentiment Decision Support')
st.write('This prototype shows how a sentiment classification model can support users when interpreting movie reviews. The prediction should be used as decision support, not as a final judgment.')

model = joblib.load(MODEL_PATH)
review_text = st.text_area('Enter a movie review:', height=180, placeholder='Example: The movie had strong acting and a powerful story...')

if st.button('Analyze Sentiment'):
    if review_text.strip() == '':
        st.warning('Please enter a review first.')
    else:
        prediction = model.predict([review_text])[0]
        confidence = None
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba([review_text])[0]
            confidence = float(np.max(proba))
        sentiment = 'Positive' if prediction == 1 else 'Negative'
        st.subheader('Prediction')
        st.write(f'Predicted sentiment: **{sentiment}**')
        if confidence is not None:
            st.write(f'Confidence score: **{confidence:.2f}**')
        else:
            st.write('Confidence score is not available for this model.')
        st.info('Human-system interaction note: This output should help users interpret reviews faster, but the model can still be wrong, especially with sarcasm, mixed opinions, or unclear wording.')
        feedback = st.radio('Do you think the prediction is correct?', ['Yes', 'No', 'Not sure'])
        st.write('User feedback can be used in future versions for human-in-the-loop improvement.')
