# email_generator.py
import os
from dotenv import load_dotenv
load_dotenv()

from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from chroma_setup import get_vectorstore
from langchain_groq import ChatGroq

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# Create a single LLM instance (reuse it)
llm = ChatGroq(model=GROQ_MODEL, temperature=0.2)

PROMPT = """
You are an expert career assistant. Using the candidate's portfolio context and the job description,
write a concise, personalized cold application email.

Candidate: {candidate_name}
Job description: {job_desc}
Portfolio (relevant snippets): {context}
Tone: {tone}

Output format:
Subject: <one short subject line under 60 characters>
Body:
<3 short paragraphs: opening, relevant experience (use portfolio facts), call-to-action>
Keep under 220 words.
"""

prompt = PromptTemplate(input_variables=["candidate_name", "job_desc", "context", "tone"], template=PROMPT)

def generate_email(candidate_name: str, job_desc: str, top_k: int = 4, tone: str = "professional"):
    vectordb = get_vectorstore()
    retriever = vectordb.as_retriever(search_kwargs={"k": top_k})

    # get the most relevant documents (LangChain will pass the raw job_desc to retriever)
    docs = retriever.get_relevant_documents(job_desc)
    context = "\n\n".join([d.page_content for d in docs])

    chain = LLMChain(llm=llm, prompt=prompt)
    result = chain.run(candidate_name=candidate_name, job_desc=job_desc, context=context, tone=tone)
    return {"result": result, "used_snippets": [d.page_content for d in docs]}