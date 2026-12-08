import time
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="AI Chatbot")
st.title("AI Chatbot")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
MODEL = "gemini-3.5-flash-lite"

with st.sidebar:
   st.header("Settings")
   system_prompt = st.text_area(
      "System prompt",
      "Tum ek friendly Hinglish tutor ho. Jawab chhote rakho.",
   )
   temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.1)
   max_tokens = st.slider("Max output tokens", 50, 2000, 500, 50)
   if st.button("Chat clear karo"):
      st.session_state["messages"] = []
      st.rerun()

if "messages" not in st.session_state:
   st.session_state["messages"] = []

for m in st.session_state["messages"]:
   with st.chat_message(m["role"]):
      st.write(m["content"])

def ask(history):
   contents = []
   for m in history[-19:]:
      role = "user" if m["role"] == "user" else "model"
      contents.append(
         types.Content(role=role, parts=[types.Part(text=m["content"])])
      )
   config = types.GenerateContentConfig(
      system_instruction=system_prompt,
      temperature=temperature,
      max_output_tokens=max_tokens,
   )
   for attempt in range(3):
      try:
         r = client.models.generate_content(
            model=MODEL, contents=contents, config=config
         )
         text = r.text or "(Jawab khaali aaya. Max tokens badha ke dekho.)"
         return text, r.usage_metadata
      except Exception:
         time.sleep(3)
   return "Abhi server busy hai, thodi der baad try karo.", None

user_msg = st.chat_input("Apna sawaal likho...")

if user_msg:
   st.session_state["messages"].append({"role": "user", "content": user_msg})
   with st.chat_message("user"):
      st.write(user_msg)
   with st.chat_message("assistant"):
      with st.spinner("Soch raha hoon..."):
         reply, usage = ask(st.session_state["messages"])
      st.write(reply)
      if usage:
         st.caption(
            f"Tokens: input {usage.prompt_token_count}, "
            f"output {usage.candidates_token_count}, "
            f"total {usage.total_token_count}"
         )
   st.session_state["messages"].append({"role": "assistant", "content": reply})
