# a-coding-guide-to-design-an-agentic-ai-system-using-a-control-plane-architecture-for-safe-modular-and-scalable-tool-driven-reasoning-workflows

following [A Coding Guide to Design an Agentic AI System Using a Control-Plane Architecture for Safe, Modular, and Scalable Tool-Driven Reasoning Workflows](https://www.marktechpost.com/2025/11/28/a-coding-guide-to-design-an-agentic-ai-system-using-a-control-plane-architecture-for-safe-modular-and-scalable-tool-driven-reasoning-workflows/)

using [control_plane_agentic_ai_system_Marktechpost.ipynb](https://github.com/Marktechpost/AI-Tutorial-Codes-Included/blob/main/Agentic%20AI%20Codes/control_plane_agentic_ai_system_Marktechpost.ipynb) as a reference

## differences from the og

- using `mistralai/mistral-large-3-675b-instruct-2512` from NVIDIA NIM via `langchain-nvidia-ai-endpoints` instead of Anthropic's Python SDK `anthropic`

## getting started

create a `.env` file with your NVIDIA NIM API key:

```shell
NVIDIA_API_KEY=nvapi-skskskssasjdkalsjdasdyourkeygoeshere
```

then 

```shell
$ uv run main.py
```
