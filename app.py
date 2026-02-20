import streamlit as st
from email_generator import generate_email
from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="Cold Email Generator", layout="centered")
st.title("Cold Email Generator — Groq + Chroma + LangChain")

st.markdown("Paste the job description and generate a tailored cold email using your portfolio.")

candidate_name = st.text_input("Your name", "Abubakar")
job_desc = st.text_area("Paste the job description here", height=220)
tone = st.selectbox("Tone", ["professional", "friendly", "direct", "brief"])
top_k = st.slider("How many portfolio snippets to use", 1, 8, 4)

if st.button("Generate Email"):
    if not job_desc.strip():
        st.warning("Paste a job description first.")
    else:
        with st.spinner("Generating..."):
            try:
                out = generate_email(candidate_name=candidate_name, job_desc=job_desc, top_k=top_k, tone=tone)
                st.subheader("Generated email")
                st.text_area("Result", value=out["result"], height=240)
                if out["used_snippets"]:
                    st.subheader("Top matched portfolio snippets (used as context)")
                    for i, s in enumerate(out["used_snippets"], start=1):
                        st.write(f"**Snippet {i}:**")
                        st.write(s[:800] + ("..." if len(s) > 800 else ""))
            except Exception as e:
                st.error(f"Error: {e}")