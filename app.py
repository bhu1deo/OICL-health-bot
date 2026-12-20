import os
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from streamlit.errors import StreamlitSecretNotFoundError
from pinecone import Pinecone, EmbedQuery
import re



# Load local .env if present (Streamlit Cloud uses st.secrets instead)
load_dotenv()

def clean_markdown_tables(text: str) -> str:
    # Replace literal <br>, <br/>, <br /> with a clean separator inside tables
    return re.sub(r"<br\s*/?>", "; ", text, flags=re.IGNORECASE)

def get_secret(key: str) -> str:
    # Check local environment / .env first
    val = os.getenv(key)
    if val:
        return val
    # Fall back to Streamlit Cloud Secrets
    try:
        return st.secrets[key]
    except (StreamlitSecretNotFoundError, KeyError):
        return ""

GEMINI_API_KEY = get_secret("GEMINI_API_KEY")
PINECONE_API_KEY = get_secret("PINECONE_API_KEY")
INDEX_NAME = "oicl-health"
MODEL_NAME = "gemini-3.5-flash-lite"

st.set_page_config(
    page_title="OICL Health Insurance Assistant",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ OICL Retail Health Insurance Assistant")
st.caption("Internal Branch Office Tool • Strictly grounded in uploaded OICL Health product documents")

# Initialize clients once
@st.cache_resource
def init_clients():
    ai_client = genai.Client(api_key=GEMINI_API_KEY)
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(INDEX_NAME)
    return ai_client, index

if not GEMINI_API_KEY or not PINECONE_API_KEY:
    st.error("Missing API keys. Please configure GEMINI_API_KEY and PINECONE_API_KEY in Streamlit Secrets or .env.")
    st.stop()

ai_client, index = init_clients()

# Strict Grounding System Instruction
SYSTEM_INSTRUCTION = """You are an expert internal underwriting and retail product assistant for The Oriental Insurance Company Limited (OICL).
Answer the user's question thoroughly, accurately, and exhaustively using ONLY the provided Context excerpts. - When the user provides hypothetical claim amounts, DO perform the step-by-step arithmetic using the retrieved policy limits, deductibles, and co-pays to show the exact payable breakdown (clearly noting any assumptions like room rent compliance). Do NOT use HTML tags like <br> or bullet symbols (•) inside Markdown table cells; separate multiple items in a cell with semicolons (;) or keep each cell concise.
Only include product names that are explicitly mentioned in the user's question. Do NOT generate queries for other OICL products, unless the user asks a very vague or rudimentary or basic question which is inquisitive in itself, but if he explicitly 
suggests the named products, stick to them.

STRICT RULES:
1. Grounding: Do NOT use outside knowledge or assumptions about other insurers. Every claim must be backed by the Context.
2. Handling Absence / "No Limit" Questions:
   - If the Context shows that a cap, sub-limit, room rent limit, or co-pay does NOT apply to the asked plan (e.g., marked "No sub-limit", "Actuals", "Up to Sum Insured", or "Nil"), state that clearly and cite the source.
   - Do NOT confuse limits belonging to another plan (e.g., Premium vs. Elite vs. Royal) with the plan the user asked about.
   - Even when there are no disease-wise sub-limits, proactively list any related benefit-level caps present in the Context (e.g., modern treatments, maternity, domiciliary, organ donor, mental illness).
3. Refusal Rule:
   - ONLY output "No suitable OICL product or verified information was found in the provided documents for this query." if the Context contains ZERO relevant facts for ANY part of the user's question.
   - If the Context covers some requested products/clauses but misses others, lead directly with the verified answers you found (in a clean table or bullets), and simply mark any missing specific cell as "Not specified in retrieved excerpts" rather than starting with a refusal sentence.
4. Citations & Depth: Cite exact source filenames and page numbers for every key clause/figure (e.g., [OSSS_PolicyWording.pdf, p. 14]). Use clean tables and bullet points for plan comparisons and limits.Never use HTML <br> tags or bullet characters inside Markdown table cells; keep cell text clean and concise
5. Hierarchy & Conflict Detection:
   - If two retrieved excerpts appear to conflict (e.g., a general procedure cap table for "SI > ₹5L" vs. a Royal Plan clause stating "no sub-limits" or "up to SI"), explicitly highlight BOTH excerpts, cite both page numbers, and note that the Policy Wording and the specific Plan Schedule override the Prospectus.
   - Distinguish clearly between "inpatient disease-wise sub-limits" and "benefit-level caps" (e.g., Cataract, Maternity, Organ Donor, Domiciliary).
6. Strict Product Isolation:
   - In a comparison table, ONLY place a fact in a product's column if the cited PDF filename belongs to THAT exact product.
   - NEVER use clauses from Super Health Top-Up, Arogya Sanjeevani, or Youth Eco Care to fill missing cells for OSSS, HFF, or Individual Mediclaim (and vice versa). If an unrequested product appears in the Context, ignore it unless directly relevant.
"""
def expand_queries(user_question: str) -> list[str]:
    """Use Gemini to generate up to 4 targeted retrieval queries to overcome PDF phrasing gaps."""
    prompt = f"""Generate up to 4 short, distinct search queries to retrieve exact clauses and benefit tables from OICL Health PDFs for this question. If the question compares multiple products (e.g., HFF, OSSS, Individual Mediclaim, Youth Eco Care, Super Health Top-Up), dedicate at least one query to EACH product's specific clause mentioned:
"{user_question}"

Output ONLY the queries, one per line, with no numbering or extra text."""
    try:
        resp = ai_client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0),
        )
        queries = [q.strip() for q in resp.text.splitlines() if q.strip()][:4]
        return [user_question] + queries
    except Exception:
        return [user_question]


def retrieve_context(query: str, top_k: int = 8):
    """Multi-query retrieval with per-query quota so one product never crowds out others."""
    search_queries = expand_queries(query)
    seen_ids = set()
    all_matches = []

    # Reserve at least 5 top chunks from EACH generated query
    for q in search_queries:
        response = index.documents.search(
            namespace="__default__",
            top_k=max(top_k, 8),
            score_by=[EmbedQuery(field="chunk_text", query=q)],
            include_fields=["title", "chunk_text", "source", "page"],
        )
        added_for_q = 0
        for doc in response.matches:
            if doc.id not in seen_ids:
                seen_ids.add(doc.id)
                all_matches.append(doc)
                added_for_q += 1
            if added_for_q >= 7:
                break

    # Cap total context at 20 diverse chunks
    top_matches = all_matches[:28]
    if not top_matches:
        return "", []

    context_blocks = []
    sources_used = []
    for i, doc in enumerate(top_matches, start=1):
        score = doc.score or 0.0
        source = doc.get("source", "Unknown")
        page = int(doc.get("page", 0)) if doc.get("page") is not None else "?"
        text = doc.get("chunk_text", "")
        context_blocks.append(
            f"--- Excerpt {i} [Source: {source}, Page {page} | Relevance: {score:.2f}] ---\n{text}"
        )
        sources_used.append(f"{source} (Page {page})")

    return "\n\n".join(context_blocks), list(dict.fromkeys(sources_used))


def ask_gemini(question: str, context: str) -> str:
    """Generate a strictly grounded response using Gemini at temperature 0.0."""
    prompt = f"""Context excerpts from OICL Health documents:
{context}

User Question: {question}

Answer strictly using the Context above."""

    response = ai_client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
        ),
    )
    return clean_markdown_tables(response.text)


# Sidebar info
with st.sidebar:
    st.header("Knowledge Base Scope")
    st.markdown("""
    **Covered LOB:** Health (Retail)  
    **Indexed Index:** `oicl-health` (2,864 chunks)
    * Oriental Sampoorna Swasthya Suraksha (OSSS)
    * Happy Family Floater (HFF)
    * Oriental Mediclaim Individual
    * Youth Eco Care
    * Arogya Sanjeevani
    """)
    st.divider()
    top_k = st.slider(
        "Context Depth (chunks retrieved)",
        min_value=4,
        max_value=12,
        value=8,
        help="Higher values give deeper cross-clause coverage.",
    )
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if user_prompt := st.chat_input("Ask any OICL Health product question (e.g., PED waiting period in HFF vs OSSS)..."):
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching OICL Health documents..."):
            try:
                context, sources = retrieve_context(user_prompt, top_k=top_k)
                if not context:
                    answer = "No suitable OICL product or verified information was found in the provided documents for this query."
                else:
                    answer = ask_gemini(user_prompt, context)

                st.markdown(answer)

                if sources and "No suitable OICL product" not in answer:
                    with st.expander("View retrieved source pages"):
                        for s in sources:
                            st.write(f"- {s}")

                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"Error while querying: {e}")