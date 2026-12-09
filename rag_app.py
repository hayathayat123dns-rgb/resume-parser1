import re, time
import numpy as np
import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types

st.set_page_config(page_title="Chat with PDF")
st.title("Chat with your PDF")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
GEN_MODEL = "gemini-3.6-flash"
EMBED_MODELS = ["gemini-embedding-001", "gemini-embedding-2"]
MAX_CHUNKS = 300

with st.sidebar:
   st.header("Settings")
   chunk_size = st.slider("Chunk size (characters)", 500, 2000, 1000, 100)
   top_k = st.slider("Top K chunks", 1, 6, 3)
   min_score = st.slider("Minimum score", 0.0, 1.0, 0.3, 0.05)
   st.caption("Chunk size badalne par PDF dobara process karo.")

def make_chunks(text, size):
   text = re.sub(r"\s+", " ", text).strip()
   overlap = size // 5
   chunks = []
   start = 0
   while start < len(text):
      chunks.append(text[start:start + size])
      start += size - overlap
   return chunks

def embed(texts, task_type, models):
   last_error = None
   for model in models:
      try:
         vectors = []
         for i in range(0, len(texts), 50):
            batch = texts[i:i + 50]
            try:
               res = client.models.embed_content(
                  model=model,
                  contents=batch,
                  config=types.EmbedContentConfig(task_type=task_type),
               )
            except Exception:
               res = client.models.embed_content(model=model, contents=batch)
            vectors.extend([e.values for e in res.embeddings])
         arr = np.array(vectors, dtype="float32")
         arr = arr / np.linalg.norm(arr, axis=1, keepdims=True)
         return arr, model
      except Exception as err:
         last_error = err
   raise RuntimeError(f"Embedding nahi bani: {last_error}")

def retrieve(question):
   qv, _ = embed([question], "RETRIEVAL_QUERY", [st.session_state["embed_model"]])
   scores = st.session_state["vectors"] @ qv[0]
   order = np.argsort(scores)[::-1][:top_k]
   return [(float(scores[i]), int(i)) for i in order if scores[i] >= min_score]

def generate(question, picked):
   context = "\n\n".join(st.session_state["chunks"][i] for _, i in picked)
   prompt = (
      "Tum ek document assistant ho. Neeche diye gaye CONTEXT ke aadhar par hi sawaal ka jawab do. "
      "Agar jawab CONTEXT mein nahi hai, to bolo: 'Document mein ye jaankari nahi hai.' "
      "Apni taraf se kuch mat jodo. "
      "Jawab usi bhasha mein do jis bhasha mein sawaal poocha gaya hai.\n\n"
      f"CONTEXT:\n{context}\n\n"
      f"SAWAAL: {question}"
   )
   for attempt in range(3):
      try:
         r = client.models.generate_content(
            model=GEN_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0),
         )
         return r.text or "(Jawab khaali aaya. Dobara try karo.)"
      except Exception:
         time.sleep(3)
   return "Abhi server busy hai, thodi der baad try karo."

uploaded = st.file_uploader("PDF upload karo", type=["pdf"])

if st.button("PDF process karo"):
   if uploaded is None:
      st.warning("Pehle PDF upload karo")
   else:
      with st.spinner("PDF padh raha hoon aur embeddings bana raha hoon..."):
         reader = PdfReader(uploaded)
         text = "\n".join((p.extract_text() or "") for p in reader.pages)
         if not text.strip():
            st.error("PDF se text nahi nikla. Shayad scanned PDF hai.")
         else:
            chunks = make_chunks(text, chunk_size)
            if len(chunks) > MAX_CHUNKS:
               chunks = chunks[:MAX_CHUNKS]
               st.warning(f"PDF bada hai, sirf pehle {MAX_CHUNKS} chunks use hue.")
            try:
               vectors, model_used = embed(chunks, "RETRIEVAL_DOCUMENT", EMBED_MODELS)
               st.session_state["chunks"] = chunks
               st.session_state["vectors"] = vectors
               st.session_state["embed_model"] = model_used
               st.session_state["messages"] = []
               st.success(f"Ready! {len(chunks)} chunks bane. Ab sawaal poochho.")
            except Exception as err:
               st.error(str(err))

if "messages" not in st.session_state:
   st.session_state["messages"] = []

for m in st.session_state["messages"]:
   with st.chat_message(m["role"]):
      st.write(m["content"])
      if m.get("sources"):
         with st.expander("Sources (kaun se chunks use hue)"):
            for score, idx, chunk in m["sources"]:
               st.caption(f"Chunk {idx + 1} | score {score:.2f}")
               st.write(chunk[:400])

if "chunks" not in st.session_state:
   st.info("Pehle PDF upload karke 'PDF process karo' dabao.")
else:
   question = st.chat_input("PDF ke baare mein sawaal poochho...")
   if question:
      st.session_state["messages"].append({"role": "user", "content": question})
      with st.chat_message("user"):
         st.write(question)
      with st.chat_message("assistant"):
         with st.spinner("Dhoondh raha hoon..."):
            try:
               picked = retrieve(question)
               if not picked:
                  answer = "Document mein ye jaankari nahi mili."
                  sources = []
               else:
                  answer = generate(question, picked)
                  sources = [(s, i, st.session_state["chunks"][i]) for s, i in picked]
            except Exception as err:
               answer = f"Error: {err}"
               sources = []
         st.write(answer)
         if sources:
            with st.expander("Sources (kaun se chunks use hue)"):
               for score, idx, chunk in sources:
                  st.caption(f"Chunk {idx + 1} | score {score:.2f}")
                  st.write(chunk[:400])
      st.session_state["messages"].append(
         {"role": "assistant", "content": answer, "sources": sources}
)
