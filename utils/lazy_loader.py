import importlib
import functools

# Helper function for lazy loading
@functools.lru_cache(maxsize=None)
def lazy_load(module_name):
    return importlib.import_module(f"modules.{module_name}")

# Map of modules for lazy loading
MODULES = {
    "introduction": "introduction", "data_preprocessing": "data_preprocessing",
    "supervised_learning": "supervised_learning", "unsupervised_learning": "unsupervised_learning",
    "neural_networks": "neural_networks", "nlp_basics": "nlp_basics",
    "computer_vision": "computer_vision", "projects": "projects",
    "generative_ai": "generative_ai", "model_evaluation": "model_evaluation",
    "ai_ethics": "ai_ethics", "time_series": "time_series",
    "reinforcement_learning": "reinforcement_learning", "mlops": "mlops",
    "advanced_nlp": "advanced_nlp", "recommendation_systems": "recommendation_systems",
    "kaggle_guide": "kaggle_guide", "research_papers": "research_papers",
    "quiz_system": "quiz_system", "progress_dashboard": "progress_dashboard",
    "code_playground": "code_playground", "upload_data": "upload_data",
    "video_tutorials": "video_tutorials", "cheatsheet": "cheatsheet",
    "interview_prep": "interview_prep", "model_arena": "model_arena",
    "nexus_tutor": "nexus_tutor", "prompt_lab": "prompt_lab",
    "neural_viz_3d": "neural_viz_3d",
    # Developer Track
    "ai_dev_stack": "ai_dev_stack", "langchain_langraph": "langchain_langraph",
    "rag_tutorial": "rag_tutorial", "agentic_ai": "agentic_ai",
    "mcp_tutorial": "mcp_tutorial", "ai_testing": "ai_testing",
    "fine_tuning": "fine_tuning", "ai_security": "ai_security",
    "multimodal_ai": "multimodal_ai", "red_teaming": "red_teaming",
    "bias_fairness": "bias_fairness", "cost_optimization": "cost_optimization",
    "observability": "observability", "openai_assistants": "openai_assistants",
    "tools_deep_dive": "tools_deep_dive", "multi_agent_systems": "multi_agent_systems",
    "synthetic_data": "synthetic_data", "performance_testing": "performance_testing",
    "ab_testing": "ab_testing"
}
