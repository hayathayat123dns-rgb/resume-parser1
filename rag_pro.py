import re, time
import numpy as np
import faiss
import requests
import streamlit as st
from bs4 import BeautifulSoup
from docx import Document
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from google import genai
from google.genai import types

st.set_page_config(page_title="Chat with documents")
st.title("Chat with your documents")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
GEN_MODEL = "gemini-3.6-flash"
EMBED_MODELS = ["gemini-embedding-001", "gemini-embedding-2"]
MAX_CHUNKS = 400

with st.sidebar:
   st.header("Settings")
   chunk_size = st.slider("Chunk size (characters)", 300, 1500, 800, 100)
   top_k = st.slider("Top K chunks", 1, 6, 4)
   min_score = st.slider("Minimum score", 0.0, 1.0, 0.3, 0.05)
   st.caption("Chunk size badalne par documents dobara process karo.")

# ---------- Loaders ----------
def load_pdf(file):
   reader = PdfReader(file)
   return "\n".join((p.extract_text() or "") for p in reader.pages)

def load_txt(file):
   return file.read().decode("utf-8", errors="ignore")

def load_docx(file):
   doc = Document(file)
   return "\n".join(p.text for p in doc.paragraphs)

def load_web(url):
   html = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20).text
   soup = BeautifulSoup(html, "html.parser")
   for tag in soup(["script", "style"]):
      tag.decompose()
   return soup.get_text(separator=" ")

def load_file(file):
   ext = file.name.lower().rsplit(".", 1)[-1]
   loaders = {"pdf": load_pdf, "txt": load_txt, "docx": load_docx}
   return loaders[ext](file)

# ---------- Splitter ----------
def split_text(text, size):
   splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=size // 5)
   return splitter.split_text(text)

# ---------- Embeddings + vector store ----------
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
            time.sleep(0.5)
         arr = np.array(vectors, dtype="float32")
         arr = arr / np.linalg.norm(arr, axis=1, keepdims=True)
         return np.ascontiguousarray(arr), model
      except Exception as err:
         last_error = err
   raise RuntimeError(f"Embedding nahi bani: {last_error}")

def build_index(records):
   texts = [r["text"] for r in records]
   vectors, model_used = embed(texts, "RETRIEVAL_DOCUMENT", EMBED_MODELS)
   index = faiss.IndexFlatIP(vectors.shape[1])
   index.add(vectors)
   return index, model_used

# ---------- Retrieval + generation ----------
def retrieve(question, allowed):
   qv, _ = embed([question], "RETRIEVAL_QUERY", [st.session_state["embed_model"]])
   index = st.session_state["index"]
   records = st.session_state["records"]
   k_big = min(index.ntotal, top_k * 5)
   scores, ids = index.search(qv, k_big)
   picked = []
   for s, i in zip(scores[0], ids[0]):
      if i == -1:
         continue
      rec = records[int(i)]
      if rec["source"] in allowed and s >= min_score:
         picked.append((float(s), rec))
   return picked[:top_k]

def generate(question, picked):
   context = "\n\n".join(f"[{r['source']}] {r['text']}" for _, r in picked)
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

def show_sources(sources):
   with st.expander("Sources (kaun se chunks use hue)"):
      for score, source, chunk_no, chunk in sources:
         st.caption(f"{source} | chunk {chunk_no} | score {score:.2f}")
         st.write(chunk[:300])

# ---------- Upload + process ----------
uploaded = st.file_uploader(
   "Documents upload karo", type=["pdf", "txt", "docx"], accept_multiple_files=True
)
url = st.text_input("Ya web page ka URL (optional)")

if st.button("Process karo"):
   if not uploaded and not url.strip():
      st.warning("Pehle kam se kam ek document ya URL do.")
   else:
      records = []
      with st.spinner("Documents padh raha hoon aur embeddings bana raha hoon..."):
         jobs = [(f.name, f) for f in uploaded]
         if url.strip():
            jobs.append((url.strip(), None))
         for name, f in jobs:
            try:
               text = load_web(name) if f is None else load_file(f)
            except Exception as err:
               st.warning(f"{name} load nahi hua: {err}")
               continue
            text = re.sub(r"[ \t]+", " ", text)
            if not text.strip():
               st.warning(f"{name} se text nahi nikla (scanned ho sakta hai).")
               continue
            for n, chunk in enumerate(split_text(text, chunk_size), start=1):
               records.append({"text": chunk, "source": name, "chunk_no": n})
         if not records:
            st.error("Koi text nahi mila.")
         else:
            if len(records) > MAX_CHUNKS:
               records = records[:MAX_CHUNKS]
               st.warning(f"Documents bade hain, sirf pehle {MAX_CHUNKS} chunks use hue.")
            try:
               index, model_used = build_index(records)
               st.session_state["records"] = records
               st.session_state["index"] = index
               st.session_state["embed_model"] = model_used
               st.session_state["messages"] = []
               counts = {}
               for r in records:
                  counts[r["source"]] = counts.get(r["source"], 0) + 1
               st.success(f"Ready! {len(records)} chunks bane.")
               st.write(counts)
            except Exception as err:
               st.error(str(err))

# ---------- Chat ----------
if "messages" not in st.session_state:
   st.session_state["messages"] = []

for m in st.session_state["messages"]:
   with st.chat_message(m["role"]):
      st.write(m["content"])
      if m.get("sources"):
         show_sources(m["sources"])

if "records" not in st.session_state:
   st.info("Pehle documents upload karke 'Process karo' dabao.")
else:
   all_sources = sorted({r["source"] for r in st.session_state["records"]})
   allowed = st.sidebar.multiselect(
      "Kin documents mein search karein", all_sources, default=all_sources
   )
   question = st.chat_input("Documents ke baare mein sawaal poochho...")
   if question:
      st.session_state["messages"].append({"role": "user", "content": question})
      with st.chat_message("user"):
         st.write(question)
      with st.chat_message("assistant"):
         with st.spinner("Dhoondh raha hoon..."):
            try:
               picked = retrieve(question, allowed)
               if not picked:
                  answer = "Document mein ye jaankari nahi mili."
                  sources = []
               else:
                  answer = generate(question, picked)
                  sources = [(s, r["source"], r["chunk_no"], r["text"]) for s, r in picked]
            except Exception as err:
               answer = f"Error: {err}"
               sources = []
         st.write(answer)
         if sources:
            show_sources(sources)
      st.session_state["messages"].append(
         {"role": "assistant", "content": answer, "sources": sources}
)
