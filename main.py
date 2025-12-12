import getpass
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Literal, TypedDict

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


# Type definitions
MetadataValue = str | int | float | bool
DocumentMetadata = dict[str, MetadataValue]


class DocumentResult(TypedDict):
    content: str
    metadata: DocumentMetadata


class SearchKnowledgeResult(TypedDict):
    tool: Literal["search_knowledge"]
    results: list[DocumentResult]
    count: int


class AssessUnderstandingResult(TypedDict):
    tool: Literal["assess_understanding"]
    topic: str
    questions: list[str]


class UpdateLearnerProfileResult(TypedDict):
    tool: Literal["update_learner_profile"]
    status: Literal["updated"]
    profile: "UserState"


class LogInteractionResult(TypedDict):
    tool: Literal["log_interaction"]
    status: Literal["logged"]
    entry_id: int


class UnknownActionResult(TypedDict):
    error: str


ToolResult = (
    SearchKnowledgeResult
    | AssessUnderstandingResult
    | UpdateLearnerProfileResult
    | LogInteractionResult
    | UnknownActionResult
)

ActionType = Literal[
    "search_knowledge",
    "assess_understanding",
    "update_learner_profile",
    "log_interaction",
]


class ActionPlanContext(TypedDict, total=False):
    intent: str


class ActionPlan(TypedDict, total=False):
    action: ActionType
    parameters: dict[str, str | dict[str, str]]
    context: ActionPlanContext


class ExecutionErrorResult(TypedDict):
    error: str
    plan: ActionPlan


class ExecutionMetadata(TypedDict):
    execution_count: int
    safety_checks_passed: bool


class ExecutionSuccessResult(TypedDict):
    success: Literal[True]
    action: ActionType
    result: ToolResult
    metadata: ExecutionMetadata


ExecutionResult = ExecutionSuccessResult | ExecutionErrorResult


class LogEntry(TypedDict):
    timestamp: str
    event: str
    details: dict[str, str]


class UserState(TypedDict):
    level: str
    topics_covered: list[str]


class ExecutionLogEntry(TypedDict):
    timestamp: str
    plan: ActionPlan
    result: ExecutionResult


class ConversationEntry(TypedDict):
    query: str
    plan: list[ActionPlan]
    results: list[ExecutionResult]
    response: str


@dataclass
class Document:
    id: str
    content: str
    metadata: DocumentMetadata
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
        self.interaction_log: list[LogEntry] = []
        self.user_state: UserState = {"level": "beginner", "topics_covered": []}

    def search_knowledge(
        self, query: str, filters: dict[str, MetadataValue] | None = None
    ) -> SearchKnowledgeResult:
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

    def assess_understanding(self, topic: str) -> AssessUnderstandingResult:
        questions: dict[str, list[str]] = {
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

    def update_learner_profile(
        self, topic: str, level: str
    ) -> UpdateLearnerProfileResult:
        if topic not in self.user_state["topics_covered"]:
            self.user_state["topics_covered"].append(topic)
        self.user_state["level"] = level
        return {
            "tool": "update_learner_profile",
            "status": "updated",
            "profile": self.user_state.copy(),
        }

    def log_interaction(
        self, event: str, details: dict[str, str]
    ) -> LogInteractionResult:
        log_entry: LogEntry = {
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


ToolFunction = Callable[..., ToolResult]


class ControlPlane:
    def __init__(self, tool_registry: ToolRegistry):
        self.tools = tool_registry
        self.safety_rules: dict[str, int | list[ActionType]] = {
            "max_tools_per_request": 4,
            "allowed_tools": [
                "search_knowledge",
                "assess_understanding",
                "update_learner_profile",
                "log_interaction",
            ],
        }
        self.execution_log: list[ExecutionLogEntry] = []

    def execute(self, plan: ActionPlan) -> ExecutionResult:
        if not self._validate_request(plan):
            return {"error": "Safety validation failed", "plan": plan}

        action = plan.get("action")
        if not action:
            return {"error": "Missing action", "plan": plan}
        params = plan.get("parameters", {})
        if not params:
            return {"error": "Missing parameters", "plan": plan}
        result = self._route_and_execute(action, params)

        success_result: ExecutionSuccessResult = {
            "success": True,
            "action": action,
            "result": result,
            "metadata": {
                "execution_count": len(self.execution_log) + 1,
                "safety_checks_passed": True,
            },
        }

        self.execution_log.append(
            {
                "timestamp": datetime.now().isoformat(),
                "plan": plan,
                "result": success_result,
            }
        )

        return success_result

    def _validate_request(self, plan: ActionPlan) -> bool:
        action = plan.get("action")
        allowed_tools = self.safety_rules.get("allowed_tools", [])
        if isinstance(allowed_tools, list) and action not in allowed_tools:
            return False
        if len(self.execution_log) >= 100:
            return False
        return True

    def _route_and_execute(
        self, action: ActionType, params: dict[str, str | dict[str, str]]
    ) -> ToolResult:
        tool_map: dict[ActionType, ToolFunction] = {
            "search_knowledge": self.tools.search_knowledge,
            "assess_understanding": self.tools.assess_understanding,
            "update_learner_profile": self.tools.update_learner_profile,
            "log_interaction": self.tools.log_interaction,
        }
        tool_func = tool_map.get(action)
        if tool_func:
            return tool_func(**params)
        return {"error": f"Unknown action: {action}"}


PLANNING_SYSTEM_PROMPT = """You are an AI tutor planning assistant. Your job is to analyze student queries and determine which tools to use.

Available tools:
1. search_knowledge - Search the knowledge base for relevant educational content
   Parameters: query (string), filters (optional dict with 'topic' or 'level')
2. assess_understanding - Generate assessment questions for a topic
   Parameters: topic (string: 'python', 'ml', or 'math')
3. update_learner_profile - Update the student's learning profile
   Parameters: topic (string), level (string: 'beginner', 'intermediate', 'advanced')
4. log_interaction - Log an interaction event
   Parameters: event (string), details (dict)

Respond ONLY with a valid JSON array of action plans. Each plan should have:
- "action": the tool name
- "parameters": dict of parameters for the tool
- "context": optional dict with "intent" explaining why this tool is used

Example response:
[
  {"action": "search_knowledge", "parameters": {"query": "python functions"}, "context": {"intent": "knowledge_retrieval"}},
  {"action": "log_interaction", "parameters": {"event": "query_processed", "details": {"query": "teach me python"}}, "context": {"intent": "logging"}}
]
"""

SYNTHESIS_SYSTEM_PROMPT = """You are an expert AI tutor. Your role is to synthesize information from various sources and provide clear, educational responses to students.

Given the student's query and the results from various tools (knowledge search, assessments, etc.), create a helpful, engaging response that:
1. Directly addresses the student's question
2. Uses the retrieved knowledge to provide accurate information
3. Adapts the explanation to the student's level
4. Encourages further learning
5. If assessment questions are provided, present them in an engaging way

Be conversational, supportive, and pedagogically effective. Use examples where helpful.
"""


class TutorAgent:
    def __init__(self, control_plane: ControlPlane):
        self.control_plane = control_plane
        self.client = ChatNVIDIA(
            model="mistralai/mistral-large-3-675b-instruct-2512",
            max_completion_tokens=4192,
        )
        self.conversation_history: list[ConversationEntry] = []

    def teach(self, student_query: str) -> str:
        plan = self._plan_actions(student_query)
        results: list[ExecutionResult] = []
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

    def _plan_actions(self, query: str) -> list[ActionPlan]:
        """Use LLM to intelligently plan which tools to use based on the query."""
        planning_prompt = f"""Student query: "{query}"

Current learner profile: {json.dumps(self.control_plane.tools.user_state)}

Analyze this query and determine which tools to use. Always include a log_interaction at the end.
Respond with ONLY a JSON array of action plans."""

        try:
            messages = [
                {"role": "system", "content": PLANNING_SYSTEM_PROMPT},
                {"role": "user", "content": planning_prompt},
            ]
            response = self.client.invoke(messages)
            raw_content = response.content if hasattr(response, "content") else response
            response_text: str = (
                str(raw_content) if not isinstance(raw_content, str) else raw_content
            )

            # Parse JSON from response
            json_start = response_text.find("[")
            json_end = response_text.rfind("]") + 1
            if json_start != -1 and json_end > json_start:
                json_str = response_text[json_start:json_end]
                plan_list = json.loads(json_str)
                # Validate and convert to ActionPlan type
                validated_plans: list[ActionPlan] = []
                for p in plan_list:
                    if isinstance(p, dict) and "action" in p and "parameters" in p:
                        validated_plans.append(
                            ActionPlan(
                                action=p["action"],
                                parameters=p["parameters"],
                                context=p.get("context", {}),
                            )
                        )
                return (
                    validated_plans if validated_plans else self._fallback_plan(query)
                )
            return self._fallback_plan(query)
        except Exception as e:
            print(f"LLM planning failed: {e}, using fallback")
            return self._fallback_plan(query)

    def _fallback_plan(self, query: str) -> list[ActionPlan]:
        """Fallback planning using keyword matching when LLM is unavailable."""
        plan: list[ActionPlan] = []
        query_lower = query.lower()

        if any(
            kw in query_lower for kw in ["what", "how", "explain", "teach", "learn"]
        ):
            plan.append(
                {
                    "action": "search_knowledge",
                    "parameters": {"query": query},
                    "context": {"intent": "knowledge_retrieval"},
                }
            )

        if any(kw in query_lower for kw in ["test", "quiz", "assess", "check"]):
            topic: Literal["python", "ml", "math"] = "python"
            if "machine learning" in query_lower or "ml" in query_lower:
                topic = "ml"
            elif "math" in query_lower or "linear algebra" in query_lower:
                topic = "math"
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

    def _synthesize_response(self, query: str, results: list[ExecutionResult]) -> str:
        """Use LLM to synthesize a coherent, educational response from tool results."""
        # Prepare context from results
        context_parts: list[str] = []
        for result in results:
            if "success" in result and result.get("success"):
                success_result = result
                tool_result = success_result.get("result", {})
                action = success_result.get("action", "unknown")

                if action == "search_knowledge" and "results" in tool_result:
                    context_parts.append("Retrieved Knowledge:")
                    for doc in tool_result.get("results", []):
                        context_parts.append(f"- {doc.get('content', '')}")

                elif action == "assess_understanding" and "questions" in tool_result:
                    context_parts.append(
                        f"Assessment Questions for {tool_result.get('topic', 'topic')}:"
                    )
                    for q in tool_result.get("questions", []):
                        context_parts.append(f"- {q}")

        context = (
            "\n".join(context_parts)
            if context_parts
            else "No specific knowledge retrieved."
        )

        synthesis_prompt = f"""Student Query: "{query}"

Tool Results:
{context}

Current learner level: {self.control_plane.tools.user_state.get("level", "beginner")}
Topics covered: {", ".join(self.control_plane.tools.user_state.get("topics_covered", [])) or "None yet"}

Please provide a helpful, educational response to the student."""

        try:
            messages = [
                {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
                {"role": "user", "content": synthesis_prompt},
            ]
            response = self.client.invoke(messages)
            raw_content = response.content if hasattr(response, "content") else response
            return str(raw_content) if not isinstance(raw_content, str) else raw_content
        except Exception as e:
            print(f"LLM synthesis failed: {e}, using fallback")
            return self._fallback_synthesize(query, results)

    def _fallback_synthesize(self, query: str, results: list[ExecutionResult]) -> str:
        """Fallback response synthesis when LLM is unavailable."""
        response_parts = [f"📝 Student Query: {query}\n"]

        for result in results:
            if "success" in result and result.get("success"):
                success_result = result
                tool_result = success_result.get("result", {})
                action = success_result.get("action")

                if action == "search_knowledge" and "results" in tool_result:
                    response_parts.append("\n📚 Retrieved Knowledge:")
                    for doc in tool_result.get("results", []):
                        response_parts.append(f"  • {doc.get('content', '')}")

                elif action == "assess_understanding" and "questions" in tool_result:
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
    allowed_tools = control_plane.safety_rules.get("allowed_tools", [])
    tool_count = len(allowed_tools) if isinstance(allowed_tools, list) else 0
    print(f"Tools: {tool_count}")
    print(f"Knowledge base: {len(retriever.documents)} documents")

    tutor: TutorAgent | None = None
    try:
        tutor = TutorAgent(control_plane)
        print("LLM-powered tutor initialized successfully")
    except Exception as e:
        print(f"Mock mode enabled (LLM unavailable: {e})")

    demo_queries = [
        "Explain Python functions to me",
        "I want to learn about machine learning",
        "Test my understanding of Python basics",
    ]

    for query in demo_queries:
        print("\n" + "-" * 50)
        print(f"📨 Query: {query}")
        print("-" * 50)
        if tutor:
            response = tutor.teach(query)
            print(response)
        else:
            plan: list[ActionPlan] = [
                {"action": "search_knowledge", "parameters": {"query": query}},
                {
                    "action": "log_interaction",
                    "parameters": {"event": "query", "details": {"query": query}},
                },
            ]
            print(f"[Fallback mode] Processing: {query}")
            for action in plan:
                result = control_plane.execute(action)
                success = result.get("success", False) if "success" in result else False
                print(f"  {action.get('action', 'unknown')}: {success}")

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Executions: {len(control_plane.execution_log)}")
    print(f"Logs: {len(tool_registry.interaction_log)}")
    print(f"Profile: {tool_registry.user_state}")


if __name__ == "__main__":
    run_demo()
