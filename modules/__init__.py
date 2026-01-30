from utils import LazyLoader

# --- EXPLICIT LAZY LOADING REGISTRY ---
# We use an explicit list of submodules to ensure only intended modules are
# exported, avoiding risks of dynamic filesystem discovery.
# This prevents eager loading of heavy dependencies during application startup,
# reducing startup time from ~12s to <0.1s.

_MODULES = [
    "introduction", "data_preprocessing", "supervised_learning", "unsupervised_learning",
    "neural_networks", "nlp_basics", "computer_vision", "projects", "generative_ai",
    "model_evaluation", "ai_ethics", "time_series", "reinforcement_learning",
    "mlops", "advanced_nlp", "recommendation_systems", "kaggle_guide", "research_papers",
    "quiz_system", "progress_dashboard", "code_playground", "upload_data",
    "video_tutorials", "cheatsheet", "interview_prep", "model_arena", "nexus_tutor", "prompt_lab",
    "neural_viz_3d", "ai_dev_stack", "langchain_langraph", "rag_tutorial", "agentic_ai",
    "mcp_tutorial", "ai_testing", "fine_tuning", "ai_security", "multimodal_ai", "red_teaming",
    "bias_fairness", "cost_optimization", "observability", "openai_assistants", "tools_deep_dive",
    "multi_agent_systems", "synthetic_data", "performance_testing", "ab_testing"
]

for name in _MODULES:
    # Use relative import path and pass __name__ for robust module resolution
    globals()[name] = LazyLoader(f".{name}", __name__)

__all__ = _MODULES
