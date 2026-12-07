import io, re, json, textwrap
from typing import List, Optional
from pydantic import BaseModel, Field
from pypdf import PdfReader
from google import genai
from google.genai import types
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
import streamlit as st

st.set_page_config(page_title="AI Resume Parser")
st.title("AI Resume Parser")
st.write("PDF resume upload Karo. Email/phone regex se aur baaki details Gemini se nikalenge.")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

class ResumeAI(BaseModel):
   name: str
   technical_skills: List[str]
   soft_skills: List[str]
   years_of_experience: Optional[str] = Field(default=None, description="Total work experience, only if clearly written in the resume")
   education: Optional[str] = Field(default=None, description="Highest degree with university name, e.g. B.A. English Honours, LNMU")

def make_pdf(r):
   e = r["years_of_experience"]
   items = [
      (r["name"], "Helvetica-Bold", 18, 50),
      (f"Email: {r['email'] or 'Not found'}", "Helvetica", 12, 50),
      (f"Phone: {r['phone'] or 'Not found'}", "Helvetica", 12, 50),
      (f"Education: {r['education'] or 'Not mentioned'}", "Helvetica", 12, 50),
      (f"Experience: {e or 'Not mentioned'}", "Helvetica", 12, 50),
      ("", "Helvetica", 12, 50),
      ("Technical Skills:", "Helvetica-Bold", 12, 50),
   ]
   for s in r["technical_skills"]:
      items.append((f"- {s}", "Helvetica", 12, 70))
   items.append(("", "Helvetica", 12, 50))
   items.append(("Soft Skills:", "Helvetica-Bold", 12, 50))
   for s in r["soft_skills"]:
      items.append((f"- {s}", "Helvetica", 12, 70))

   buffer = io.BytesIO()
   c = canvas.Canvas(buffer, pagesize=A4)
   page_h = A4[1]
   y = page_h - 60
   for text, font, size, x in items:
      for part in textwrap.wrap(text, 85) or [""]:
         if y < 60:
            c.showPage()
            y = page_h - 60
         c.setFont(font, size)
         c.drawString(x, y, part)
         y -= size + 6
   c.save()
   return buffer.getvalue()

def parse_resume(file):
   reader = PdfReader(file)
   text = ""
   for page in reader.pages:
      text += (page.extract_text() or "") + "\n"

   if not text.strip():
      return None, "PDF se text nahi nikla. Shayad scanned PDF hai."

   emails = re.findall(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", text)
   phones = re.findall(r"(?:\+91[\s-]?)?[6-9]\d{9}", text)

   prompt = (
      "Extract the candidate's information from this resume. "
      "Keep technical and soft skills separate. "
      "List only skills, not course names. "
      "If a field is not present, leave it empty. Do not guess.\n\n" + text
   )

   try:
      response = client.models.generate_content(
         model="gemini-3.6-flash",
         contents=prompt,
         config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ResumeAI,
            temperature=0,
         ),
      )
      result = json.loads(response.text)
   except Exception as err:
      return None, str(err)

   result.setdefault("name", "Name not found")
   result.setdefault("education", None)
   result.setdefault("years_of_experience", None)
   result.setdefault("technical_skills", [])
   result.setdefault("soft_skills", [])

   result["email"] = emails[0] if emails else None
   result["phone"] = phones[0] if phones else None

   return result, None

uploaded = st.file_uploader("Resume PDF upload Karo", type=["pdf"])

if st.button("Parse Resume"):
   if uploaded is None:
      st.warning("Pehle resume PDF upload Karo")
   else:
      with st.spinner("Resume parse ho raha hai..."):
         result, error = parse_resume(uploaded)
      if error:
         st.error(error)
      else:
         st.session_state["result"] = result
         st.session_state["pdf_bytes"] = make_pdf(result)

if "result" in st.session_state:
   st.subheader("Parsed Resume")
   st.json(st.session_state["result"])
   st.download_button(
      "Summary PDF download",
      data=st.session_state["pdf_bytes"],
      file_name="resume_summary.pdf",
      mime="application/pdf",
)
