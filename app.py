import os
import re
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from streamlit.errors import StreamlitSecretNotFoundError
from pinecone import Pinecone, EmbedQuery

# Load local .env if present (Streamlit Cloud uses st.secrets instead)
load_dotenv()

def get_secret(key: str) -> str:
    val = os.getenv(key)
    if val:
        return val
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

SYSTEM_INSTRUCTION = """You are an expert internal underwriting and retail product assistant for The Oriental Insurance Company Limited (OICL).
Answer the user's question thoroughly, accurately, and exhaustively using ONLY the provided Context excerpts.
At the beginning of every RELEVANT question's answer please explain to the user the concept of network hospitals (https://orientalinsurance.org.in/network-hospitals), PPN, emergency hospitalization rules, TPA and reimbursement claims, cashless claims along with timelines for claim settlement, etc. 

STRICT RULES:
1. Grounding: Do NOT use outside knowledge or assumptions about other insurers. Every claim must be backed by the Context.
2. Handling Absence / "No Limit" Questions:
   - If the Context shows that a cap, sub-limit, room rent limit, or co-pay does NOT apply to the asked plan (e.g., marked "No sub-limit", "Actuals", "Up to Sum Insured", or "Nil"), state that clearly and cite the source.
   - Do NOT confuse limits belonging to another plan (e.g., Premium vs. Elite vs. Royal) with the plan the user asked about.
   - Even when there are no disease-wise sub-limits, proactively list any related benefit-level caps present in the Context (e.g., modern treatments, maternity, domiciliary, organ donor, mental illness).
3. Refusal Rule:
   - ONLY output "No suitable OICL product or verified information was found in the provided documents for this query." if the Context contains ZERO relevant facts for ANY part of the user's question.
   - If the Context covers some requested products/clauses but misses others, lead directly with the verified answers you found, and simply mark any missing specific cell as "Not specified in retrieved excerpts" rather than starting with a refusal sentence.
4. Citations & Depth:
   - Cite exact source filenames and page numbers for every key clause/figure (e.g., [OSSS_PolicyWording.pdf, p. 14]). Use clean tables and bullet points for plan comparisons and limits.
   - Do NOT use HTML tags like <br> or bullet symbols (•) inside Markdown table cells; separate multiple items in a cell with semicolons (;) or keep each cell concise.
   - When the user provides hypothetical claim amounts, DO perform the step-by-step arithmetic using the retrieved policy limits, deductibles, and co-pays to show the exact payable breakdown.
5. Hierarchy & Conflict Detection:
   - If two retrieved excerpts appear to conflict (e.g., a general procedure cap table for "SI > ₹5L" vs. a Royal Plan clause stating "no sub-limits" or "up to SI"), explicitly highlight BOTH excerpts, cite both page numbers, and note that the Policy Wording and the specific Plan Schedule override the Prospectus.
   - Distinguish clearly between "inpatient disease-wise sub-limits" and "benefit-level caps" (e.g., Cataract, Maternity, Organ Donor, Domiciliary).
6. Strict Product Isolation:
   - In a comparison table, ONLY place a fact in a product's column if the cited PDF filename belongs to THAT exact product.
   - NEVER use clauses from Super Health Top-Up, Arogya Sanjeevani, or Youth Eco Care to fill missing cells for OSSS, HFF, or Individual Mediclaim (and vice versa).
7. Proactive Guided Follow-Ups:
   - At the VERY END of every answer, ALWAYS add a block starting with `<<<FOLLOWUPS>>>` followed by exactly 3 short, practical next questions (one per line, no bullets or numbers) that uncover important nuances, traps, or next steps related to what the user just asked (for example: room rent deductions, waiting periods, PED buyback, dependent age-out rules, or top-up options).
   - Keep each follow-up under 14 words and written in plain, customer-friendly language.
8. If Query is regarding health insurance: Moreover in every answer make the user aware of PRE Existing diseases wait period, Permanently Excluded Diseases, Sub limits for specific diseases/cappings and also proportionate deduction and pre-post hospitalization benefits, all this information should be derived from the Uploaded documents only of OICL."""


def clean_markdown_tables(text: str) -> str:
    return re.sub(r"<br\s*/?>", "; ", text, flags=re.IGNORECASE)


def parse_followups(raw_text: str) -> tuple[str, list[str]]:
    """Split Gemini's response into the main answer and up to 3 follow-up button labels."""
    if "<<<FOLLOWUPS>>>" not in raw_text:
        return clean_markdown_tables(raw_text).strip(), []

    main_part, followup_part = raw_text.split("<<<FOLLOWUPS>>>", 1)
    followups = []
    for line in followup_part.splitlines():
        cleaned = re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip()
        if cleaned:
            followups.append(cleaned)
    return clean_markdown_tables(main_part).strip(), followups[:3]


def expand_queries(user_question: str) -> list[str]:
    prompt = f"""Generate up to 4 short, distinct search queries to retrieve exact clauses and benefit tables from OICL Health PDFs for this question. Only include product names that are explicitly mentioned in the user's question. Do NOT generate queries for other OICL products.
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
    search_queries = expand_queries(query)
    seen_ids = set()
    all_matches = []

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


def ask_gemini(question: str, context: str) -> tuple[str, list[str]]:
    prompt = f"""Context excerpts from OICL Health documents:
{context}

User Question: {question}

Answer strictly using the Context above, and end with the <<<FOLLOWUPS>>> block."""

    response = ai_client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
        ),
    )
    return parse_followups(response.text)


# Sidebar
with st.sidebar:
    st.header("Knowledge Base Scope")
    st.markdown("""
    **Covered LOB:** Health (Retail)  
    **Indexed Index:** `oicl-health` (2,864 chunks)
    * Oriental Sampoorna Swasthya Suraksha (OSSS)
    * Happy Family Floater (HFF)
    * Oriental Mediclaim Individual
    * Youth Eco Care
    * Super Health Top-Up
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
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.latest_followups = []
        st.session_state.pending_prompt = None
        st.rerun()

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "latest_followups" not in st.session_state:
    st.session_state.latest_followups = []

def set_prompt(text: str):
    st.session_state.pending_prompt = text

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Initial starter buttons (shown only before first message)
if len(st.session_state.messages) == 0:
    st.subheader("Not sure what to ask? Start here:")

    st.button(
        "📖 Explain Health Insurance in Detail (Beginner's Guide)",
        use_container_width=True,
        
        on_click=set_prompt,
        args=(
            "Explain retail health insurance in detail for a complete beginner using Oriental Insurance Company (OICL) products. "
            "Cover: (1) what health insurance covers (hospitalization, day care, pre/post-hospitalization), "
            "(2) Individual vs Family Floater vs Super Health Top-Up, "
            "(3) key terms to know (Sum Insured, Waiting Period, Pre-Existing Disease, Room Rent Limit, Proportionate Deduction, Co-pay, Deductible, Cumulative Bonus), "
            "(4) cashless vs reimbursement claims, and "
            "(5) a brief overview of OICL's main retail health plans (OSSS, HFF, Individual Mediclaim, Youth Eco Care, Super Health Top-Up, Arogya Sanjeevani).",
        ),
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.button(
            "👨‍👩‍👧‍👦 Cover for My Whole Family",
            use_container_width=True,
            on_click=set_prompt,
            args=("I want one single health insurance policy for myself, my spouse, and kids. Compare the best Oriental plans (HFF vs OSSS) in simple terms.",),
        )
        st.button(
            "🩺 Existing Sugar / BP / Heart Issues",
            use_container_width=True,
            on_click=set_prompt,
            args=("If someone already has diabetes, high BP, or a heart condition, how long before Oriental pays for treatment? Can the waiting period be reduced?",),
        )
    with col2:
        st.button(
            "🛏️ Room Rent & Deductions",
            use_container_width=True,
            on_click=set_prompt,
            args=("If I pick a single AC private room during hospitalization, will Oriental pay the full bill or deduct money from doctor fees too? Compare across plans.",),
        )
        st.button(
            "⬆️ Top-Up Over Office Policy",
            use_container_width=True,
            on_click=set_prompt,
            args=("I already have ₹5 lakh office health insurance and want extra cover above ₹5 lakh. How does Oriental Super Health Top-Up work?",),
        )
    with col3:
        st.button(
            "🧑‍🎓 Young Adult / First Job",
            use_container_width=True,
            on_click=set_prompt,
            args=("I am in my 20s and healthy. What are the simplest Oriental health policy options for me, like Youth Eco Care vs Individual Mediclaim?",),
        )
        st.button(
            "🤰 Maternity, Cataract & OPD",
            use_container_width=True,
            on_click=set_prompt,
            args=("Which Oriental health policies cover maternity/delivery, cataract surgery, and telemedicine/OPD? Explain the waiting periods and caps simply.",),
        )

# Dynamic follow-up buttons shown AFTER every assistant answer
elif st.session_state.latest_followups and not st.session_state.pending_prompt:
    st.markdown("**Explore next (recommended nuances to check):**")
    cols = st.columns(len(st.session_state.latest_followups))
    for i, suggestion in enumerate(st.session_state.latest_followups):
        with cols[i]:
            st.button(
                f"→ {suggestion}",
                key=f"followup_{len(st.session_state.messages)}_{i}",
                use_container_width=True,
                on_click=set_prompt,
                args=(suggestion,),
            )

# Handle either button click or typed chat input
typed_prompt = st.chat_input("Ask any OICL Health product question (e.g., PED waiting period in HFF vs OSSS)...")
user_prompt = st.session_state.pending_prompt or typed_prompt

if user_prompt:
    st.session_state.pending_prompt = None
    st.session_state.latest_followups = []
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching OICL Health documents..."):
            try:
                context, sources = retrieve_context(user_prompt, top_k=top_k)
                if not context:
                    answer = "No suitable OICL product or verified information was found in the provided documents for this query."
                    followups = []
                else:
                    answer, followups = ask_gemini(user_prompt, context)

                st.markdown(answer)

                if sources and "No suitable OICL product" not in answer:
                    with st.expander("View retrieved source pages"):
                        for s in sources:
                            st.write(f"- {s}")

                st.session_state.messages.append({"role": "assistant", "content": answer})
                st.session_state.latest_followups = followups
                st.rerun()
            except Exception as e:
                st.error(f"Error while querying: {e}")