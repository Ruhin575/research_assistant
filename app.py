"""
Streamlit Frontend: Visuals, Chat Interface, and State Management.
"""

import streamlit as st
import plotly.express as px
import os
import time

# Import Backend
from backend import (
    AIService, Ingestor, QAEngine, LibraryManager, 
    MindMapper, AudioGen, Feedback
)

# --- App Config ---
st.set_page_config(
    page_title="Research Assistant Pro",
    page_icon="🎓",
    layout="wide"
)

# --- Service Initialization (Cached) ---
@st.cache_resource
def load_services():
    ai = AIService()
    return {
        "ai": ai,
        "ingestor": Ingestor(),
        "qa": QAEngine(ai),
        "library": LibraryManager(),
        "mindmap": MindMapper(),
        "audio": AudioGen(),
        "feedback": Feedback()
    }

services = load_services()

# --- Session State ---
if "history" not in st.session_state: st.session_state.history = []
if "messages" not in st.session_state: st.session_state.messages = []
if "search_results" not in st.session_state: st.session_state.search_results = []

# --- Helper: Visualizations ---
def render_timeline(papers):
    """Draws a Plotly Bubble Chart."""
    if not papers: return
    data = [{
        "Year": p.year, 
        "Citations": p.citation_count, 
        "Title": p.title[:30]+"...", 
        "Complexity": p.complexity,
        "Intent": p.intent
    } for p in papers]
    
    fig = px.scatter(
        data, x="Year", y="Citations", size="Citations", color="Intent",
        hover_name="Title", title="Research Evolution Timeline", template="plotly_dark"
    )
    st.plotly_chart(fig, use_container_width=True, help="Visual history of search results.")

# --- MAIN UI ---
def main():
    st.title("🎓 Research Assistant Pro")
    
    # --- Sidebar ---
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Polyglot Support
        lang = st.selectbox("Language / भाषा", ["English", "Hindi", "French", "Spanish"], 
                           help="Select language for chat and summaries.")
        
        # API Status
        if services["ai"].use_openai:
            st.success("✅ OpenAI Intelligent Mode")
        else:
            st.warning("⚠️ Local Mode (Limited)")
            
        st.divider()
        st.write(f"📚 Saved Papers: **{len(services['library'].papers)}**")
        min_year = st.number_input("Filter Year", 2000, 2025, 2015)

    # --- Tabs ---
    t_search, t_lib, t_battle, t_feed = st.tabs(
        ["🔍 Search", "📚 My Shelf", "⚔️ Compare (Battle)", "📧 Feedback"]
    )

    # 1. SEARCH TAB
    with t_search:
        query = st.text_input("Research Topic", placeholder="e.g. Generative AI in Medicine")
        
        if st.button("Search arXiv", type="primary"):
            with st.spinner("Fetching papers..."):
                st.session_state.search_results = services["ingestor"].search_arxiv(query, min_year=min_year)
        
        if st.session_state.search_results:
            with st.expander("📈 View Timeline", expanded=True):
                render_timeline(st.session_state.search_results)
            
            for p in st.session_state.search_results:
                with st.container():
                    c1, c2 = st.columns([0.8, 0.2])
                    c1.markdown(f"### {p.title}")
                    c1.caption(f"{p.year} | {', '.join(p.authors[:3])} | {p.complexity.upper()}")
                    
                    if c2.button("💾 Save", key=f"s_{p.paper_id}"):
                        services["library"].save(p)
                        st.toast(f"Saved {p.title[:10]}...")
                    
                    if c2.button("✨ Analyze", key=f"a_{p.paper_id}"):
                        st.session_state.selected = p
                        st.rerun()
                    st.divider()

        # Modal-like Detail View
        if "selected" in st.session_state:
            p = st.session_state.selected
            st.markdown("---")
            st.header(f"🧠 Deep Dive: {p.title}")
            
            col_a, col_b = st.columns(2)
            with col_a:
                st.subheader("Summary")
                with st.spinner("Generating summary..."):
                    summ = services["ai"].summarize(p.abstract, lang)
                    st.info(summ)
                
                if st.button("🎧 Play Podcast Intro"):
                    script = services["ai"].generate_podcast_script(p.title, summ)
                    path = f"pod_{p.paper_id}.mp3"
                    if services["audio"].speak(script, path):
                        st.audio(path)
            
            with col_b:
                st.subheader("Concept Map")
                dot = services["mindmap"].build(p.abstract)
                if dot: st.graphviz_chart(dot)
            
            if st.button("Close Analysis"):
                del st.session_state.selected
                st.rerun()

    # 2. LIBRARY TAB
    with t_lib:
        papers = list(services["library"].papers.values())
        if not papers: st.info("Library is empty. Save papers from Search.")
        else:
            for p in papers:
                with st.expander(f"{p.title}"):
                    st.write(p.abstract)
                    if st.button("🗑️ Delete", key=f"del_{p.paper_id}"):
                        services["library"].remove(p.paper_id)
                        st.rerun()

    # 3. BATTLE MODE TAB
    with t_battle:
        st.header("⚔️ Comparative Analysis")
        shelf = list(services["library"].papers.values())
        if not shelf:
            st.error("Add papers to Shelf first!")
        else:
            choices = st.multiselect("Select papers to compare (Max 3)", [p.title for p in shelf])
            
            if st.button("Initialize Comparison"):
                selected = [p for p in shelf if p.title in choices]
                with st.status("Reading PDFs & Indexing...") as status:
                    for p in selected:
                        if not p.content:
                            status.write(f"Downloading {p.title[:15]}...")
                            p.content = services["ingestor"].download_pdf(p.url)
                    services["qa"].index_papers(selected)
                    st.session_state.messages = [] # Reset chat
                    st.session_state.battle_active = True
                    status.update(label="Ready!", state="complete")
            
            # Chat Interface
            if st.session_state.get("battle_active"):
                for m in st.session_state.messages:
                    st.chat_message(m["role"]).write(m["content"])
                
                if prompt := st.chat_input("Ask a comparison question..."):
                    st.session_state.messages.append({"role": "user", "content": prompt})
                    st.chat_message("user").write(prompt)
                    
                    with st.spinner("Thinking..."):
                        res = services["qa"].answer(prompt, lang)
                        st.session_state.messages.append({"role": "assistant", "content": res["answer"]})
                        st.chat_message("assistant").write(res["answer"])
                        with st.expander("Source Context"):
                            st.text(res["context"])

    # 4. FEEDBACK TAB
    with t_feed:
        with st.form("feed_form"):
            name = st.text_input("Name")
            msg = st.text_area("Message")
            if st.form_submit_button("Send"):
                ok, txt = services["feedback"].send(name, "User", msg)
                if ok: st.success(txt)
                else: st.error(txt)

if __name__ == "__main__":
    main()