import streamlit as st
from dotenv import load_dotenv
import os

# Load environment variables (must be before other imports)
load_dotenv()

import streamlit.components.v1 as components
import json
from streamlit_option_menu import option_menu
from utils.news_fetcher import fetch_ai_news
from utils.lazy_loader import LazyLoader

# =============================================================================
# LAZY LOAD MODULES
# =============================================================================
# Create a mapping of module names to their lazy loaders.
# This avoids importing all modules at startup, improving performance.
MODULES = {
    # Curriculum
    "introduction": LazyLoader("modules.introduction"),
    "data_preprocessing": LazyLoader("modules.data_preprocessing"),
    "supervised_learning": LazyLoader("modules.supervised_learning"),
    "unsupervised_learning": LazyLoader("modules.unsupervised_learning"),
    "neural_networks": LazyLoader("modules.neural_networks"),
    "nlp_basics": LazyLoader("modules.nlp_basics"),
    "computer_vision": LazyLoader("modules.computer_vision"),
    "projects": LazyLoader("modules.projects"),
    "generative_ai": LazyLoader("modules.generative_ai"),
    "model_evaluation": LazyLoader("modules.model_evaluation"),
    "ai_ethics": LazyLoader("modules.ai_ethics"),
    "time_series": LazyLoader("modules.time_series"),
    "reinforcement_learning": LazyLoader("modules.reinforcement_learning"),
    "mlops": LazyLoader("modules.mlops"),
    "advanced_nlp": LazyLoader("modules.advanced_nlp"),
    "recommendation_systems": LazyLoader("modules.recommendation_systems"),
    "kaggle_guide": LazyLoader("modules.kaggle_guide"),
    "research_papers": LazyLoader("modules.research_papers"),
    "quiz_system": LazyLoader("modules.quiz_system"),
    "progress_dashboard": LazyLoader("modules.progress_dashboard"),
    "code_playground": LazyLoader("modules.code_playground"),
    "upload_data": LazyLoader("modules.upload_data"),
    "video_tutorials": LazyLoader("modules.video_tutorials"),
    "cheatsheet": LazyLoader("modules.cheatsheet"),
    "interview_prep": LazyLoader("modules.interview_prep"),
    "model_arena": LazyLoader("modules.model_arena"),
    "nexus_tutor": LazyLoader("modules.nexus_tutor"),
    "prompt_lab": LazyLoader("modules.prompt_lab"),
    "neural_viz_3d": LazyLoader("modules.neural_viz_3d"),

    # Developer Track
    "ai_dev_stack": LazyLoader("modules.ai_dev_stack"),
    "langchain_langraph": LazyLoader("modules.langchain_langraph"),
    "rag_tutorial": LazyLoader("modules.rag_tutorial"),
    "agentic_ai": LazyLoader("modules.agentic_ai"),
    "mcp_tutorial": LazyLoader("modules.mcp_tutorial"),
    "ai_testing": LazyLoader("modules.ai_testing"),
    "fine_tuning": LazyLoader("modules.fine_tuning"),
    "ai_security": LazyLoader("modules.ai_security"),
    "multimodal_ai": LazyLoader("modules.multimodal_ai"),
    "red_teaming": LazyLoader("modules.red_teaming"),
    "bias_fairness": LazyLoader("modules.bias_fairness"),
    "cost_optimization": LazyLoader("modules.cost_optimization"),
    "observability": LazyLoader("modules.observability"),
    "openai_assistants": LazyLoader("modules.openai_assistants"),
    "tools_deep_dive": LazyLoader("modules.tools_deep_dive"),
    "multi_agent_systems": LazyLoader("modules.multi_agent_systems"),
    "synthetic_data": LazyLoader("modules.synthetic_data"),
    "performance_testing": LazyLoader("modules.performance_testing"),
    "ab_testing": LazyLoader("modules.ab_testing"),
}

# Helper to call show() on a module
def show_module(name):
    """Retrieves and calls the show() function of a lazily-loaded module."""
    if name in MODULES:
        MODULES[name].show()
    else:
        st.error(f"Module '{name}' not found.")

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="A&A AI",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# GOOGLE ANALYTICS 4 TRACKING
# =============================================================================
import os

GA_MEASUREMENT_ID = os.getenv("GA_MEASUREMENT_ID", "")

if GA_MEASUREMENT_ID:
    ga_code = f"""
    <!-- Google tag (gtag.js) -->
    <script async src="https://www.googletagmanager.com/gtag/js?id={GA_MEASUREMENT_ID}"></script>
    <script>
      window.dataLayer = window.dataLayer || [];
      function gtag(){{dataLayer.push(arguments);}}
      gtag('js', new Date());
      gtag('config', '{GA_MEASUREMENT_ID}');
    </script>
    """
    components.html(ga_code, height=0)

# =============================================================================
# ENTERPRISE-GRADE CSS SYSTEM
# =============================================================================
st.markdown("""
<style>
    /* ==========================================================================
       RESET & BASICS
       ========================================================================== */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        -webkit-font-smoothing: antialiased;
    }
    
    /* Remove Streamlit Bloat */
    #MainMenu, footer, header {visibility: hidden; height: 0;}
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {display: none;}
    .stDeployButton {display: none;}
    
    /* App Background */
    .stApp {
        background-color: #fbfbfd; /* Apple System Gray 6 */
    }
    
    /* ==========================================================================
       DENSE LAYOUT & WHITESPACE REMOVAL
       ========================================================================== */
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 2rem !important;
        max-width: 1400px !important; /* WIDE LAYOUT */
        margin: 0 auto !important;
    }
    
    header { visibility: hidden !important; }

    /* ==========================================================================
       CUSTOM NAVBAR COMPONENT
       ========================================================================== */
    /* We will use Streamlit's container for this, styled to float */
    div[data-testid="stVerticalBlock"] > div:first-child {
        /* This targets the top area */
        z-index: 999;
    }

    /* ==========================================================================
       DENSE LAYOUT & WHITESPACE REMOVAL
       ========================================================================== */
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 2rem !important;
        max-width: 1400px !important;
    }
    
    header { visibility: hidden !important; }

    /* ==========================================================================
       TYPOGRAPHY - Dense & Modern (Refined)
       ========================================================================== */
    h1 {
        font-family: -apple-system, sans-serif !important;
        font-weight: 700 !important;
        font-size: 1.4rem !important; /* Reduced from 1.6rem */
        letter-spacing: -0.01em !important;
        color: #1d1d1f !important;
        margin-bottom: 0.2rem !important;
        padding-top: 0 !important;
    }
    
    h2, h3 {
        color: #1d1d1f !important;
        margin-top: 0.6rem !important; /* Reduced margin */
        margin-bottom: 0.3rem !important;
    }

    h2 { font-size: 1.1rem !important; }
    h3 { font-size: 0.95rem !important; }
    
    p, li, label {
        font-size: 13.5px !important;
        line-height: 1.4 !important;
        color: #3b3b3b !important;
    }
    
    /* Exclude Material Icons from being touched by global span rules if possible,
       but better to be specific. Restricting strict styling to markdown paragraphs. */
    .stMarkdown p, .stMarkdown li, .stMarkdown ul, .stMarkdown ol, .stMarkdown label {
        font-size: 13.5px !important;
        line-height: 1.4 !important;
        color: #3b3b3b !important;
    }
    
    /* Input fields Text */
    input, textarea {
        font-size: 13.5px !important;
    }
    
    /* Specific overrides for expanders to ensure icons work */
    .streamlit-expanderHeader {
        font-size: 14px !important;
        color: #1d1d1f !important;
    }
    
    /* Remove generic span/div overrides that break icons */
    :not(.material-icons) > span {
         /* Safety check: do nothing globally */
    }

    /* ==========================================================================
       APPLE BACKGROUND SYSTEM
       ========================================================================== */
    /* Main Page Background - Apple 'Smoke' */
    .stApp {
        background-color: #f5f5f7 !important;
    }
    
    /* Ensure text is standard dark gray */
    .stMarkdown, p, h1, h2, h3, li, label, div {
        color: #1d1d1f !important;
    }

    /* ==========================================================================
       "VIBRANT PILL" TABS (Lighter Apple Blue)
       ========================================================================== */
    .stTabs {
        margin-top: 0px;
    }
    
    /* The Track */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(255, 255, 255, 0.6); /* Translucent white track */
        backdrop-filter: blur(10px);
        padding: 4px;
        border-radius: 12px;
        border-bottom: none !important;
        margin-bottom: 0.8rem;
        display: flex;
        justify-content: flex-start;
        flex-wrap: wrap;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05); /* Subtle depth */
    }

    /* The Tab Item */
    .stTabs [data-baseweb="tab"] {
        height: 32px;
        padding: 0 16px;
        border-radius: 8px;
        border: none !important;
        background-color: transparent !important;
        color: #6e6e73;
        font-weight: 500;
        font-size: 13px;
        flex-grow: 1;
        max-width: 180px;
    }

    /* ==========================================================================
       HIERARCHICAL TAB COLOR SYSTEM
       ========================================================================== */
    
    /* LEVEL 1: MAIN TABS (Blue) */
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%) !important;
        color: #0d47a1 !important;
        box-shadow: 0 2px 6px rgba(13, 71, 161, 0.15);
        border: 1px solid rgba(13, 71, 161, 0.1) !important;
    }

    /* LEVEL 2: NESTED TABS (e.g., Curriculum Modules - Soft Orange) */
    div[data-baseweb="tab-panel"] .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%) !important;
        color: #e65100 !important;
        box-shadow: 0 2px 6px rgba(230, 81, 0, 0.15);
        border: 1px solid rgba(230, 81, 0, 0.1) !important;
    }

    /* LEVEL 3: DEEP NESTED TABS (e.g., Content Topics - Soft Teal) */
    div[data-baseweb="tab-panel"] div[data-baseweb="tab-panel"] .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #e0f2f1 0%, #b2dfdb 100%) !important;
        color: #004d40 !important;
        box-shadow: 0 2px 6px rgba(0, 77, 64, 0.15);
        border: 1px solid rgba(0, 77, 64, 0.1) !important;
    }
    
    /* ==========================================================================
       CARDS & SURFACES (White on Gray)
       ========================================================================== */
    .feature-box, .content-card {
        background: #ffffff !important; /* Pure white cards */
        padding: 1.5rem;
        border-radius: 16px;
        border: 1px solid rgba(255,255,255,0.5);
        box-shadow: 0 2px 10px rgba(0,0,0,0.03); /* Soft shadow */
    }
    .bento-box:hover {
        transform: scale(1.02);
    }
    .bento-blue { background: linear-gradient(135deg, #e0f2ff 0%, #dbeafe 100%); }
    .bento-purple { background: linear-gradient(135deg, #f3e8ff 0%, #e9d5ff 100%); }
    .bento-orange { background: linear-gradient(135deg, #fff7ed 0%, #fed7aa 100%); }
    .bento-green { background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%); }
    
    /* ==========================================================================
       MOBILE RESPONSIVENESS
       ========================================================================== */
    
    /* Tablets and below (768px) */
    @media (max-width: 768px) {
        /* Hero Section - Reduce font sizes */
        h1[style*="5.5rem"] {
            font-size: 3rem !important;
        }
        
        p[style*="1.6rem"] {
            font-size: 1.2rem !important;
        }
        
        /* Reduce padding on hero */
        div[style*="padding: 5rem"] {
            padding: 2rem 1rem !important;
        }
        
        /* Make columns stack on mobile */
        .row-widget.stHorizontalBlock {
            flex-direction: column !important;
        }
        
        .row-widget.stHorizontalBlock > div {
            width: 100% !important;
            margin-bottom: 1rem;
        }
        
        /* Adjust max width for mobile */
        .block-container {
            max-width: 100% !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
    }
    
    /* Mobile phones (480px and below) */
    @media (max-width: 480px) {
        /* Hero - Even smaller */
        h1[style*="5.5rem"] {
            font-size: 2.2rem !important;
        }
        
        p[style*="1.6rem"] {
            font-size: 1rem !important;
        }
        
        /* Compact padding */
        div[style*="padding: 5rem"] {
            padding: 1.5rem 0.5rem !important;
        }
        
        /* Tabs wrap better */
        .stTabs [data-baseweb="tab-list"] {
            flex-wrap: wrap !important;
        }
        
        .stTabs [data-baseweb="tab"] {
            max-width: none !important;
            flex-grow: 1;
            min-width: 100px;
        }
    }
    .bento-purple { background: linear-gradient(135deg, #f3e8ff 0%, #e9d5ff 100%); }
    .bento-green { background: linear-gradient(135deg, #dcfce7 0%, #bbf7d0 100%); }
    .bento-orange { background: linear-gradient(135deg, #ffedd5 0%, #fed7aa 100%); }
    
    .bento-icon { font-size: 24px; margin-bottom: 10px; }
    .bento-title { font-weight: 700; font-size: 16px; color: #1e3a8a; margin-bottom: 4px; }
    .bento-desc { font-size: 13px; color: #475569; line-height: 1.3; }

    hr { margin: 1rem 0 !important; border-top: 1px solid #e5e5ea; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    button { border-radius: 8px !important; }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# HEADER (New Brand Identity)
# =============================================================================
# =============================================================================
# HEADER (New Brand Identity)
# =============================================================================
st.markdown("""
<div style="
    display: flex; 
    align-items: center; 
    justify-content: center; 
    gap: 15px; 
    padding-bottom: 15px;
">
    <div style="font-size: 40px; filter: drop-shadow(0 2px 4px rgba(0,0,0,0.1));">🧬</div>
    <h1 style='
        margin: 0; 
        padding: 0; 
        font-size: 38px; 
        font-weight: 800; 
        letter-spacing: -1px; 
        color: #111827;
        line-height: 1;
    '>
        A&A <span style='background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>AI</span>
    </h1>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# UNIFIED NAVIGATION (Vibrant Pills & SEO Routing)
# =============================================================================
from utils.seo_manager import setup_seo_routing, update_url, inject_seo_meta

# Define Navigation Options (Text Only, Icons handled by option_menu)
nav_options = ["Home", "Curriculum", "Developers", "Lab", "Reference", "Dashboard"]
icons = ["house-fill", "journal-code", "code-slash", "cpu-fill", "archive-fill", "grid-1x2-fill"]

# Initialize SEO-friendly Routing
# This reads ?nav=XXX from URL and sets the state
current_nav = setup_seo_routing(nav_options, nav_options[0])

def navigate_to(page_name):
    st.session_state.nav_selection = page_name
    update_url(page_name) # Sync URL on click

# Render Option Menu
selected_nav = option_menu(
    menu_title=None,
    options=nav_options,
    icons=icons,
    default_index=nav_options.index(st.session_state.nav_selection),
    orientation="horizontal",
    styles={
        "container": {
            "padding": "8px", 
            "background-color": "#ffffff", 
            "border-radius": "16px",
            "box-shadow": "0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03)",
            "border": "1px solid rgba(0,0,0,0.05)"
        },
        "icon": {"font-size": "18px"}, # Color removed to allow inheritance
        "nav-link": {
            "font-size": "16px", 
            "text-align": "center", 
            "margin": "0px 4px", 
            "--hover-color": "#eff6ff",
            "border-radius": "10px",
            "padding": "10px 16px",
            "font-weight": "500",
            "color": "#64748b" # Default color set here
        },
        "nav-link-selected": {
            "background-color": "#2563eb", 
            "color": "white", 
            "font-weight": "600",
            "box-shadow": "0 4px 12px rgba(37, 99, 235, 0.3)"
        },
    },
    key='navigation_menu',
    on_change=lambda key: navigate_to(st.session_state[key]) # Sync state
)



# --- SIDEBAR TUTOR ---
show_module("nexus_tutor")

# --- HOME TAB ---
if st.session_state.nav_selection == "Home":
    inject_seo_meta(
        title="A&A AI - The Ultimate AI Learning Hub",
        description="Master Artificial Intelligence, Deep Learning, and Agentic AI with our free, open-source curriculum.",
        keywords=["AI Course", "Deep Learning Tutorial", "Free AI Education", "A&A AI"]
    )
    st.markdown("<br>", unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("<br>", unsafe_allow_html=True)

    # 1. SYSTEM CAPABILITIES (ULTRA-COMPACT BENTO ROW)
    st.markdown("### 🌌 The Neural Grid")
    
    # Ultra-Compact Layout: 4 Columns in 1 Row
    modules_map = [
        {"icon": "🎓", "title": "Academy", "desc": "Theory & Deep Learning", "bg": "#eff6ff", "border": "#bfdbfe", "shadow": "rgba(59, 130, 246, 0.1)", "target": "Curriculum"},
        {"icon": "💻", "title": "Dev Track", "desc": "RAG, Agents & MCP", "bg": "#f5f3ff", "border": "#ddd6fe", "shadow": "rgba(139, 92, 246, 0.1)", "target": "Developers"},
        {"icon": "🛠️", "title": "Neural Lab", "desc": "Arena, 3D & Playground", "bg": "#fff7ed", "border": "#fed7aa", "shadow": "rgba(249, 115, 22, 0.1)", "target": "Lab"},
        {"icon": "🧠", "title": "Research", "desc": "Papers & Reference", "bg": "#f0fdf4", "border": "#bbf7d0", "shadow": "rgba(16, 185, 129, 0.1)", "target": "Reference"}
    ]
    
    # Responsive Grid: 4 columns on desktop, automatically stacks on mobile
    cols = st.columns(4, gap="medium")
    
    for i, mod in enumerate(modules_map):
        col_index = i % 4  # Distribute across 4 columns
        with cols[col_index]:
            # Static Card (No cursor pointer)
            st.markdown(f"""
            <div style="background: {mod['bg']}; border: 1px solid {mod['border']}; padding: 15px; border-radius: 12px; min-height: 130px; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center; box-shadow: 0 2px 5px {mod['shadow']};">
                <div style="font-size: 2rem; margin-bottom: 5px;">{mod['icon']}</div>
                <div style="font-weight: 700; color: #111; font-size: 1rem; margin-bottom: 2px;">{mod['title']}</div>
                <div style="font-size: 0.8rem; color: #666; line-height: 1.2;">{mod['desc']}</div>
            </div>
            """, unsafe_allow_html=True)
            st.button(f"Open", key=f"nav_btn_{i}", use_container_width=True, on_click=lambda t=mod['target']: navigate_to(t))

    st.markdown("---")

    # 2. VISUAL INTELLIGENCE FEED
    st.markdown("### 📡 Global Intelligence Feed")
    with st.spinner("Analyzing global signals..."):
        latest_news = fetch_ai_news(limit=15)
    
    news_json = json.dumps(latest_news)
    
    # ... (Keep Carousel HTML logic same, omitted for brevity, just ensure it renders) ...
    # Re-inserting Carousel HTML for completeness since replace overwrites block
    carousel_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
            body {{ font-family: 'Inter', sans-serif; margin: 0; overflow: hidden; background: transparent; }}
            .carousel {{ position: relative; width: 100%; height: 380px; perspective: 1000px; }}
            .carousel-track-container {{ overflow: hidden; width: 100%; height: 100%; padding: 10px 0; }}
            .carousel-track {{ display: flex; transition: transform 0.6s cubic-bezier(0.25, 1, 0.5, 1); gap: 20px; padding-left: 10px; }}
            .card {{ flex: 0 0 300px; background: rgba(255, 255, 255, 0.9); border-radius: 20px; overflow: hidden; text-decoration: none; color: inherit; box-shadow: 0 4px 15px rgba(0,0,0,0.05); border: 1px solid rgba(255,255,255,0.6); transition: transform 0.3s ease; height: 340px; display: flex; flex-direction: column; }}
            .card:hover {{ transform: translateY(-5px); box-shadow: 0 12px 25px rgba(0,0,0,0.1); }}
            .card-image {{ height: 160px; width: 100%; background-size: cover; background-position: center; position: relative; }}
            .badge {{ position: absolute; top: 12px; left: 12px; background: rgba(0,0,0,0.6); color: white; padding: 4px 10px; border-radius: 12px; font-size: 10px; font-weight: 700; text-transform: uppercase; backdrop-filter: blur(4px); }}
            .card-content {{ padding: 16px; display: flex; flex-direction: column; flex-grow: 1; justify-content: space-between; }}
            .date {{ font-size: 11px; color: #888; margin-bottom: 6px; font-weight: 600; }}
            .title {{ font-size: 16px; font-weight: 700; color: #111; line-height: 1.4; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; display: -webkit-box; }}
            .read-more {{ margin-top: 12px; font-size: 13px; color: #2563eb; font-weight: 600; }}
        </style>
    </head>
    <body>
        <div class="carousel" id="carousel">
            <div class="carousel-track-container">
                <div class="carousel-track" id="track"></div>
            </div>
        </div>
        <script>
            const newsData = {news_json};
            const track = document.getElementById('track');
            newsData.forEach(item => {{
                const card = document.createElement('a');
                card.className = 'card'; card.href = item.link; card.target = '_blank';
                card.innerHTML = `<div class="card-image" style="background-image: url('${{item.image}}');"><div class="badge">${{item.source}}</div></div><div class="card-content"><div><div class="date">${{item.date}}</div><div class="title">${{item.title}}</div></div><div class="read-more">Read Article →</div></div>`;
                track.appendChild(card);
            }});
            let idx = 0; const w = 320;
            setInterval(() => {{
                idx++; if (idx > newsData.length - 2) idx = 0;
                track.style.transform = `translateX(-${{idx * w}}px)`;
            }}, 4000);
        </script>
    </body>
    </html>
    """
    components.html(carousel_html, height=400, scrolling=False)

# --- TAB 2: CURRICULUM ---
if st.session_state.nav_selection == "Curriculum":
    inject_seo_meta(
        title="AI Curriculum - Deep Learning & ML Mastery",
        description="Comprehensive modules covering Neural Networks, NLP, Computer Vision, and Generative AI.",
        keywords=["AI Curriculum", "Machine Learning Syllabus", "Deep Learning Modules"]
    )
    # Nested Tabs for Modules
    mod_tabs = st.tabs([
        "Fundamentals", "Data", "Supervised", "Unsupervised", "Neural Nets", 
        "Computer Vision", "NLP", "Advanced NLP", "Time Series", "Rec Sys", "Reinforcement", "Generative AI", "Ethics"
    ])
    
    with mod_tabs[0]: show_module("introduction")
    with mod_tabs[1]: show_module("data_preprocessing")
    with mod_tabs[2]: show_module("supervised_learning")
    with mod_tabs[3]: show_module("unsupervised_learning")
    with mod_tabs[4]: show_module("neural_networks")
    with mod_tabs[5]: show_module("computer_vision")
    with mod_tabs[6]: show_module("nlp_basics")
    with mod_tabs[7]: show_module("advanced_nlp")
    with mod_tabs[8]: show_module("time_series")
    with mod_tabs[9]: show_module("recommendation_systems")
    with mod_tabs[10]: show_module("reinforcement_learning")
    with mod_tabs[11]: show_module("generative_ai")
    with mod_tabs[12]: show_module("ai_ethics")


# --- TAB 3: DEVELOPER TRACK ---
if st.session_state.nav_selection == "Developers":
    inject_seo_meta(
        title="AI Developer Track - Build Agents & RAG",
        description="Advanced tutorials for building RAG systems, AI Agents, and scalable LLM applications.",
        keywords=["AI Agents", "RAG Tutorial", "LangChain Guide", "AI Engineering"]
    )
    st.markdown("""
    ### 💻 Developer & Tester Track
    Build production-grade AI applications. From API calls to Agentic systems.
    """)
    dev_tabs = st.tabs([
        "🛠️ AI Stack", "🔗 LangChain", "📚 RAG", "🤖 Agents", "🔌 MCP", "🧪 Testing",
        "🎛️ Fine-Tuning", "🔐 Security", "👁️ Multi-Modal", "🔴 Red Teaming", "⚖️ Fairness",
        "💰 Cost Opt", "📊 Observability", "🤖 Assistants API", "🛠️ Deep Dives",
        "👥 Multi-Agent", "🎲 Synthetic Data", "⚡ Perf Test", "📈 A/B Test"
    ])
    with dev_tabs[0]: show_module("ai_dev_stack")
    with dev_tabs[1]: show_module("langchain_langraph")
    with dev_tabs[2]: show_module("rag_tutorial")
    with dev_tabs[3]: show_module("agentic_ai")
    with dev_tabs[4]: show_module("mcp_tutorial")
    with dev_tabs[5]: show_module("ai_testing")
    with dev_tabs[6]: show_module("fine_tuning")
    with dev_tabs[7]: show_module("ai_security")
    with dev_tabs[8]: show_module("multimodal_ai")
    with dev_tabs[9]: show_module("red_teaming")
    with dev_tabs[10]: show_module("bias_fairness")
    with dev_tabs[11]: show_module("cost_optimization")
    with dev_tabs[12]: show_module("observability")
    with dev_tabs[13]: show_module("openai_assistants")
    with dev_tabs[14]: show_module("tools_deep_dive")
    with dev_tabs[15]: show_module("multi_agent_systems")
    with dev_tabs[16]: show_module("synthetic_data")
    with dev_tabs[17]: show_module("performance_testing")
    with dev_tabs[18]: show_module("ab_testing")


# --- TAB 4: LAB ---
if st.session_state.nav_selection == "Lab":
    inject_seo_meta(
        title="Neural AI Lab - Interactive Experiments",
        description="Experiment with 3D Neural Networks, LLM Prompt Engineering, and Model Arenas.",
        keywords=["AI Lab", "Neural Network Visualizer", "Prompt Engineering Tool"]
    )
    lab_tabs = st.tabs(["⚔️ Arena", "🧊 3D Net", "🧪 Prompt Lab", "Playground", "Quiz", "Upload", "Projects"])
    with lab_tabs[0]: show_module("model_arena")
    with lab_tabs[1]: show_module("neural_viz_3d")
    with lab_tabs[2]: show_module("prompt_lab")
    with lab_tabs[3]: show_module("code_playground")
    with lab_tabs[4]: show_module("quiz_system")
    with lab_tabs[5]: show_module("upload_data")
    with lab_tabs[6]: show_module("projects")


# --- TAB 5: REFERENCE ---
if st.session_state.nav_selection == "Reference":
    inject_seo_meta(
        title="AI Reference Library - Cheat Sheets & Papers",
        description="Curated collection of AI research papers, cheat sheets, and video tutorials for Developers (LangChain, RAG) and Testers (Red Teaming, Eval).",
        keywords=["AI Cheat Sheet", "ML Papers", "AI Resources", "LLM Evaluation", "AI Red Teaming"]
    )
    ref_tabs = st.tabs(["CheatSheet", "Videos", "Interviews", "Papers", "MLOps"])
    with ref_tabs[0]: show_module("cheatsheet")
    with ref_tabs[1]: show_module("video_tutorials")
    with ref_tabs[2]: show_module("interview_prep")
    with ref_tabs[3]: show_module("research_papers")
    with ref_tabs[4]: show_module("mlops")

# --- TAB 6: DASHBOARD ---
if st.session_state.nav_selection == "Dashboard":
    show_module("progress_dashboard")

# =============================================================================
# GLOBAL FOOTER
# =============================================================================
st.markdown("""
<div style="text-align: center; margin-top: 5rem; padding-top: 2rem; border-top: 1px solid #e5e5ea; color: #86868b; font-size: 12px;">
    Copyright © 2025 vikas.singh.info@gmail.com. All rights reserved. <br>
    <a href="#" style="color: #86868b; text-decoration: none; margin: 0 10px;">Privacy Policy</a>
    <a href="#" style="color: #86868b; text-decoration: none; margin: 0 10px;">Terms of Use</a>
    <a href="#" style="color: #86868b; text-decoration: none; margin: 0 10px;">Site Map</a>
</div>
""", unsafe_allow_html=True)
