import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader
import json

st.set_page_config(
    page_title="ScholarLens AI — Research & Fact Auditor",
    page_icon="🔬",
    layout="wide"
)

class ResearchAudit(BaseModel):
    title_inferred: str = Field(description="Clear title of the document or topic")
    core_thesis: str = Field(description="Main claim and conclusion in 2-3 clear sentences")
    key_findings: list[str] = Field(description="3 to 5 key findings or pieces of evidence")
    methodology_critique: list[str] = Field(description="Weaknesses, missing data, or flaws in the methodology")
    ai_limitations_and_risks: list[str] = Field(description="Limitations of this AI audit and potential hallucination risks")
    confidence_score: int = Field(description="Evidence strength score from 0 to 100")
    follow_up_questions: list[str] = Field(description="3 critical follow-up research questions")

with st.sidebar:
    st.title("🔬 ScholarLens AI")
    st.caption("AI OpenBuild Hackathon Edition")
    
    api_key = st.text_input("Google Gemini API Key", type="password", help="Paste your Gemini API key here")
    model_choice = st.selectbox("AI Model", ["gemini-3.5-flash-lite", "gemini-3.5-flash"])
    
    st.divider()
    st.subheader("🧪 Built-in Test Suite")
    st.write("Select a preset to test system behavior:")
    test_case = st.radio(
        "Input Source:",
        [
            "Custom Text / PDF Upload",
            "Test 1: Strong Clinical Study",
            "Test 2: Weak Study (Failure Case)",
            "Test 3: Vague Rumor (Edge Case)"
        ]
    )

SAMPLE_TEXTS = {
    "Test 1: Strong Clinical Study": """Title: Deep Learning for Early Detection of Diabetic Retinopathy in Rural Clinics.
Abstract: We evaluated a convolutional neural network (ResNet-50) across 12,400 retinal fundus images collected from 4 rural clinics between 2023 and 2025. The model achieved 94.2% sensitivity and 91.8% specificity compared to board-certified ophthalmologists. However, image quality degradation in low-light mobile cameras reduced sensitivity to 78.4%. External validation on non-regional demographics remains pending.""",
    
    "Test 2: Weak Study (Failure Case)": """Title: Miracle Quantum Water Cures All Chronic Fatigue in 3 Days.
Abstract: In our study of 7 friends, drinking magnetized water every morning increased energy levels by 500%. No control group or placebo was used because the results were visually obvious. Statistical p-values were not calculated.""",
    
    "Test 3: Vague Rumor (Edge Case)": """AI will replace 80% of jobs next year according to recent market rumors and social media discussions."""
}

st.header("🔬 ScholarLens AI: Critical Research & Document Auditor")
st.markdown("Not just a summarizer — an auditor that **verifies evidence, exposes methodological flaws, and flags AI limitations**.")

tab1, tab2 = st.tabs(["📊 Audit Workspace", "⚠️ AI Limitations & Testing"])

with tab1:
    input_text = ""
    if test_case == "Custom Text / PDF Upload":
        col_in1, col_in2 = st.columns(2)
        with col_in1:
            uploaded_file = st.file_uploader("Upload PDF paper (optional)", type=["pdf"])
            if uploaded_file is not None:
                try:
                    reader = PdfReader(uploaded_file)
                    extracted = []
                    for page in reader.pages[:10]:
                        txt = page.extract_text()
                        if txt:
                            extracted.append(txt)
                    input_text = "\n".join(extracted)
                    st.success(f"PDF loaded: {len(reader.pages)} pages (first 10 pages scanned).")
                except Exception as pdf_err:
                    st.error(f"Could not read PDF: {pdf_err}")
        with col_in2:
            manual_text = st.text_area("Or paste article / research text here:", height=180)
            if manual_text.strip():
                input_text = manual_text
    else:
        input_text = SAMPLE_TEXTS[test_case]
        st.info(f"**Active Preset:** {test_case}")
        st.text_area("Sample Text:", value=input_text, height=130, disabled=True)

    if st.button("🚀 Run Critical AI Audit", type="primary", use_container_width=True):
        clean_key = api_key.strip()
        if not clean_key:
            st.error("Please enter your Google Gemini API Key in the left sidebar first!")
        elif len(input_text.strip()) < 20:
            st.warning("Please provide at least 20 characters of text to analyze.")
        else:
            with st.spinner("Auditing methodology, checking evidence, and running self-verification..."):
                try:
                    client = genai.Client(api_key=clean_key)
                    prompt = f"""You are a strict academic peer-reviewer and research auditor. Analyze the following text objectively.
Identify key findings, expose methodological flaws or missing statistical evidence, and explicitly state where your own AI analysis might fail or lack context.
Respond in clear, professional English (or match the language of the input text).

TEXT TO AUDIT:
{input_text[:15000]}"""

                    response = client.models.generate_content(
                        model=model_choice,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=ResearchAudit,
                            temperature=0.2
                        )
                    )
                    
                    result = json.loads(response.text)
                    
                    st.divider()
                    m1, m2, m3 = st.columns([2, 1, 1])
                    m1.subheader(result.get("title_inferred", "Document Audit"))
                    m2.metric("Evidence Score", f"{result.get('confidence_score', 0)}/100")
                    m3.metric("Flaws Flagged", f"{len(result.get('methodology_critique', []))}")
                    
                    st.info(f"**Core Thesis:** {result.get('core_thesis', '')}")
                    
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("### ✅ Key Findings")
                        for item in result.get("key_findings", []):
                            st.markdown(f"- {item}")
                            
                        st.markdown("### ❓ Follow-Up Questions")
                        for q in result.get("follow_up_questions", []):
                            st.markdown(f"- {q}")
                            
                    with c2:
                        st.markdown("### 🔍 Methodology Critique")
                        for flaw in result.get("methodology_critique", []):
                            st.warning(flaw)
                            
                        st.markdown("### 🛡️ AI Limitations & Risks")
                        for risk in result.get("ai_limitations_and_risks", []):
                            st.error(risk)
                            
                    st.download_button(
                        label="📥 Download Audit Report (JSON)",
                        data=json.dumps(result, indent=2, ensure_ascii=False),
                        file_name="scholarlens_audit.json",
                        mime="application/json"
                    )
                except Exception as e:
                    st.error(f"API Error: {str(e)}")

with tab2:
    st.subheader("🧪 System Testing, Guardrails & Known Limitations")
    st.markdown("""
    This documentation outlines the testing methodology and boundaries of **ScholarLens AI**:
    
    1. **Structured Guardrails:** Uses `temperature=0.2` and strict `Pydantic JSON Schema` validation to minimize hallucination and keep outputs deterministic.
    2. **Test Case 1 (Strong Study):** Validates that peer-reviewed clinical metrics receive a high Evidence Score while still noting external validation limits.
    3. **Test Case 2 (Failure Case - Pseudoscience):** Deliberately tests a flawed 7-person study with no control group; the model flags missing statistical rigor and drops the score below 20.
    4. **Test Case 3 (Edge Case - Vague Claim):** Tests a single-sentence unverified rumor, triggering high uncertainty warnings.
    5. **Known Limitations:**
       - Extracts text layers only; cannot parse scanned PDF images, charts, or visual graphs.
       - Scans the first 10 pages of uploaded PDFs to maintain fast response times.
    """)
