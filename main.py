import getpass
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

import numpy as np
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()


def install_deps():
    deps = ["langchain-nvidia-ai-endpoints", "numpy", "scikit-learn"]
    for dep in deps:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", dep])


try:
    from langchain_nvidia_ai_endpoints import ChatNVIDIA
except ImportError:
    install_deps()
    from langchain_nvidia_ai_endpoints import ChatNVIDIA

if not os.environ.get("NVIDIA_API_KEY", "").startswith("nvapi-"):
    nvidia_api_key = getpass.getpass("Enter your NVIDIA API key: ")
    assert nvidia_api_key.startswith("nvapi-"), (
        f"{nvidia_api_key[:5]}... is not a valid key"
    )
    os.environ["NVIDIA_API_KEY"] = nvidia_api_key


@dataclass
class Document:
    id: str
    content: str
    metadata: dict[str, Any]
    embedding: np.ndarray | None = None


class SimpleRAGRetriever:
    def __init__(self):
        self.documents = self._init_knowledge_base()

    def _init_knowledge_base(self) -> list[Document]:
        docs = [
            Document(
                "cs101",
                "Python basics: Variables store data. Use x=5 for integers, name='Alice' for strings. Print with print().",
                {"topic": "python", "level": "beginner"},
            ),
            Document(
                "cs102",
                "Functions encapsulate reusable code. Define with def func_name(params): and call with func_name(args).",
                {"topic": "python", "level": "intermediate"},
            ),
            Document(
                "cs103",
                "Object-oriented programming uses classes. class MyClass: defines structure, __init__ initializes instances.",
                {"topic": "python", "level": "advanced"},
            ),
            Document(
                "math101",
                "Linear algebra: Vectors are ordered lists of numbers. Matrix multiplication combines transformations.",
                {"topic": "math", "level": "intermediate"},
            ),
            Document(
                "ml101",
                "Machine learning trains models on data to make predictions. Supervised learning uses labeled examples.",
                {"topic": "ml", "level": "beginner"},
            ),
            Document(
                "ml102",
                "Neural networks are composed of layers. Each layer applies weights and activation functions to transform inputs.",
                {"topic": "ml", "level": "advanced"},
            ),
        ]
        for i, doc in enumerate(docs):
            doc.embedding = np.random.rand(128)
            doc.embedding[i * 20 : (i + 1) * 20] += 2
        return docs

    def retrieve(self, query: str, top_k: int = 2) -> list[Document]:
        query_embedding = np.random.rand(128)
        scores = [
            cosine_similarity([query_embedding], [doc.embedding])[0][0]
            for doc in self.documents
        ]
        top_indices = np.argsort(scores)[-top_k:][::-1]
        return [self.documents[i] for i in top_indices]


class ToolRegistry:
    def __init__(self, retriever: SimpleRAGRetriever):
        self.retriever = retriever
        self.interaction_log = []
        self.user_state = {"level": "beginner", "topics_covered": []}

    def search_knowledge(self, query: str, filters: dict | None = None) -> dict:
        docs = self.retriever.retrieve(query, top_k=2)
        if filters:
            docs = [
                d
                for d in docs
                if all(d.metadata.get(k) == v for k, v in filters.items())
            ]
        return {
            "tool": "search_knowledge",
            "results": [{"content": d.content, "metadata": d.metadata} for d in docs],
            "count": len(docs),
        }

    def assess_understanding(self, topic: str) -> dict:
        questions = {
            "python": [
                "What keyword defines a function?",
                "How do you create a variable?",
            ],
            "ml": ["What is supervised learning?", "Name two types of ML algorithms."],
            "math": ["What is a vector?", "Explain matrix multiplication."],
        }
        return {
            "tool": "assess_understanding",
            "topic": topic,
            "questions": questions.get(topic, ["General comprehension check."]),
        }

    def update_learner_profile(self, topic: str, level: str) -> dict:
        if topic not in self.user_state["topics_covered"]:
            self.user_state["topics_covered"].append(topic)
        self.user_state["level"] = level
        return {
            "tool": "update_learner_profile",
            "status": "updated",
            "profile": self.user_state.copy(),
        }

    def log_interaction(self, event: str, details: dict) -> dict:
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "event": event,
            "details": details,
        }
        self.interaction_log.append(log_entry)
        return {
            "tool": "log_interaction",
            "status": "logged",
            "entry_id": len(self.interaction_log),
        }


class ControlPlane:
    def __init__(self, tool_registry: ToolRegistry):
        self.tools = tool_registry
        self.safety_rules = {
            "max_tools_per_request": 4,
            "allowed_tools": [
                "search_knowledge",
                "assess_understanding",
                "update_learner_profile",
                "log_interaction",
            ],
        }
        self.execution_log = []

    def execute(self, plan: dict[str, Any]) -> dict[str, Any]:
        if not self._validate_request(plan):
            return {"error": "Safety validation failed", "plan": plan}

        action = plan.get("action")
        if not action:
            return {"error": "Missing action", "plan": plan}
        params = plan.get("parameters", {})
        if not params:
            return {"error": "Missing parameters", "plan": plan}
        result = self._route_and_execute(action, params)

        self.execution_log.append(
            {"timestamp": datetime.now().isoformat(), "plan": plan, "result": result}
        )

        return {
            "success": True,
            "action": action,
            "result": result,
            "metadata": {
                "execution_count": len(self.execution_log),
                "safety_checks_passed": True,
            },
        }

    def _validate_request(self, plan: dict) -> bool:
        action = plan.get("action")
        if action not in self.safety_rules["allowed_tools"]:
            return False
        if len(self.execution_log) >= 100:
            return False
        return True

    def _route_and_execute(self, action: str, params: dict) -> Any:
        tool_map = {
            "search_knowledge": self.tools.search_knowledge,
            "assess_understanding": self.tools.assess_understanding,
            "update_learner_profile": self.tools.update_learner_profile,
            "log_interaction": self.tools.log_interaction,
        }
        tool_func = tool_map.get(action)
        if tool_func:
            return tool_func(**params)
        return {"error": f"Unknown action: {action}"}


class TutorAgent:
    def __init__(self, control_plane: ControlPlane):
        self.control_plane = control_plane
        self.client = ChatNVIDIA(
            model="mistralai/mistral-large-3-675b-instruct-2512",
            max_completion_tokens=4192,
        )
        self.conversation_history = []

    def teach(self, student_query: str) -> str:
        plan = self._plan_actions(student_query)
        results = []
        for action_plan in plan:
            result = self.control_plane.execute(action_plan)
            results.append(result)

        response = self._synthesize_response(student_query, results)

        self.conversation_history.append(
            {
                "query": student_query,
                "plan": plan,
                "results": results,
                "response": response,
            }
        )
        return response

    def _plan_actions(self, query: str) -> list[dict]:
        plan = []
        query_lower = query.lower()

        if any(kw in query_lower for kw in ["what", "how", "explain", "teach"]):
            plan.append(
                {
                    "action": "search_knowledge",
                    "parameters": {"query": query},
                    "context": {"intent": "knowledge_retrieval"},
                }
            )

        if any(kw in query_lower for kw in ["test", "quiz", "assess", "check"]):
            topic = "python" if "python" in query_lower else "ml"
            plan.append(
                {
                    "action": "assess_understanding",
                    "parameters": {"topic": topic},
                    "context": {"intent": "assessment"},
                }
            )

        plan.append(
            {
                "action": "log_interaction",
                "parameters": {"event": "query_processed", "details": {"query": query}},
                "context": {"intent": "logging"},
            }
        )

        return plan

    def _synthesize_response(self, query: str, results: list[dict]) -> str:
        response_parts = [f"Student Query: {query}\n"]

        for result in results:
            if result.get("success") and "result" in result:
                tool_result = result["result"]

                if result["action"] == "search_knowledge":
                    response_parts.append("\n📚 Retrieved Knowledge:")
                    for doc in tool_result.get("results", []):
                        response_parts.append(f"  • {doc['content']}")

                elif result["action"] == "assess_understanding":
                    response_parts.append("\n✅ Assessment Questions:")
                    for q in tool_result.get("questions", []):
                        response_parts.append(f"  • {q}")

        return "\n".join(response_parts)


def run_demo():
    print("=" * 70)
    print("Control Plane as a Tool: RAG AI Tutor Demo")
    print("=" * 70)

    retriever = SimpleRAGRetriever()
    tool_registry = ToolRegistry(retriever)
    control_plane = ControlPlane(tool_registry)

    print("System initialized")
    print(f"Tools: {len(control_plane.safety_rules['allowed_tools'])}")
    print(f"Knowledge base: {len(retriever.documents)} documents")

    try:
        tutor = TutorAgent(control_plane)
    except Exception as _:
        print("Mock mode enabled")
        tutor = None

    demo_queries = [
        "Explain Python functions to me",
        "I want to learn about machine learning",
        "Test my understanding of Python basics",
    ]

    for query in demo_queries:
        print("\n--- Query ---")
        if tutor:
            print(tutor.teach(query))
        else:
            plan = [
                {"action": "search_knowledge", "parameters": {"query": query}},
                {
                    "action": "log_interaction",
                    "parameters": {"event": "query", "details": {}},
                },
            ]
            print(query)
            for action in plan:
                result = control_plane.execute(action)
                print(f"{action['action']}: {result.get('success', False)}")

    print("Summary")
    print(f"Executions: {len(control_plane.execution_log)}")
    print(f"Logs: {len(tool_registry.interaction_log)}")
    print(f"Profile: {tool_registry.user_state}")


if __name__ == "__main__":
    run_demo()
