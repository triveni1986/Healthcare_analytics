"""
Agentic AI: autonomous agents with tool use, memory, and planning.
Implements: ReAct pattern, tool registry, multi-step reasoning.
"""
import logging
from typing import List, Dict, Any, Callable
from enum import Enum
from datetime import datetime
import json

logger = logging.getLogger(__name__)


class AgentState(Enum):
    """Agent execution states."""
    THINKING = "thinking"
    ACTING = "acting"
    OBSERVING = "observing"
    DONE = "done"


class Tool:
    """Represents a tool the agent can use."""
    
    def __init__(self, name: str, description: str, func: Callable, input_schema: Dict[str, Any]):
        self.name = name
        self.description = description
        self.func = func
        self.input_schema = input_schema
    
    def execute(self, **kwargs) -> str:
        """Execute the tool."""
        try:
            result = self.func(**kwargs)
            return str(result)
        except Exception as e:
            logger.error(f"Tool {self.name} execution error: {e}")
            return f"Error: {str(e)}"


class Memory:
    """Agent memory: stores conversation history and reasoning steps."""
    
    def __init__(self, max_history: int = 50):
        self.history = []
        self.max_history = max_history
    
    def add(self, role: str, content: str, tool_calls: List[str] = None):
        """Add entry to memory."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "role": role,
            "content": content,
            "tool_calls": tool_calls or []
        }
        self.history.append(entry)
        
        # Keep only recent history
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
    
    def get_context(self) -> str:
        """Get memory as context for LLM."""
        context = "Recent conversation history:\n"
        for entry in self.history[-10:]:  # Last 10 entries
            context += f"\n[{entry['role']}]: {entry['content']}"
            if entry['tool_calls']:
                context += f"\n  Tools used: {', '.join(entry['tool_calls'])}"
        return context
    
    def clear(self):
        """Clear memory."""
        self.history.clear()


class Agent:
    """Autonomous agent with ReAct pattern: Reasoning + Acting."""
    
    def __init__(self, name: str, llm_client: Any = None):
        self.name = name
        self.llm_client = llm_client
        self.tools: Dict[str, Tool] = {}
        self.memory = Memory()
        self.state = AgentState.THINKING
        self.max_iterations = 10
    
    def register_tool(self, tool: Tool):
        """Register a tool the agent can use."""
        self.tools[tool.name] = tool
        logger.info(f"Agent {self.name}: registered tool '{tool.name}'")
    
    def _format_tools_for_prompt(self) -> str:
        """Format available tools for LLM prompt."""
        tools_text = "Available tools:\n"
        for tool_name, tool in self.tools.items():
            tools_text += f"\n- {tool_name}: {tool.description}"
            tools_text += f"\n  Input schema: {json.dumps(tool.input_schema)}\n"
        return tools_text
    
    def think(self, query: str) -> str:
        """Think: LLM generates reasoning and action plan."""
        system_prompt = f"""You are {self.name}, an intelligent agent.

{self._format_tools_for_prompt()}

For each query, follow the ReAct pattern:
1. Thought: Explain your reasoning
2. Action: Use a tool if needed (format: "Action: tool_name with param1=value1")
3. Observation: (You will receive the tool result)
4. Final Answer: Provide the final response

Remember to use tools strategically and cite sources.
"""
        
        memory_context = self.memory.get_context()
        prompt = f"{memory_context}\n\nQuery: {query}"
        
        self.memory.add("user", query)
        
        # Simulate LLM thinking (in production, call actual LLM)
        # For now, return a placeholder
        thought = f"I need to search for information about: {query}"
        self.memory.add("agent", thought)
        return thought
    
    def act(self, action: str) -> str:
        """Act: Execute a tool."""
        # Parse action (simplified: "tool_name with param=value")
        parts = action.split(" with ")
        tool_name = parts[0].replace("Action: ", "").strip()
        
        if tool_name not in self.tools:
            return f"Unknown tool: {tool_name}"
        
        tool = self.tools[tool_name]
        
        # Parse parameters (simplified)
        params = {}
        if len(parts) > 1:
            param_str = parts[1]
            for param in param_str.split(","):
                k, v = param.split("=")
                params[k.strip()] = v.strip()
        
        result = tool.execute(**params)
        self.memory.add("tool", f"Executed {tool_name}", [tool_name])
        return result
    
    def run(self, query: str) -> Dict[str, Any]:
        """Run agent: think + act loop until done."""
        self.memory.clear()
        iteration = 0
        final_answer = None
        
        while iteration < self.max_iterations:
            iteration += 1
            self.state = AgentState.THINKING
            
            # Think
            thought = self.think(query)
            if "Final Answer:" in thought:
                final_answer = thought.split("Final Answer:")[-1].strip()
                break
            
            # Act (simplified: if thought mentions a tool, use it)
            self.state = AgentState.ACTING
            if "Action:" in thought:
                observation = self.act(thought)
                self.state = AgentState.OBSERVING
                
                # Update query with observation for next iteration
                query = f"{query}\n\nPrevious observation: {observation}"
        
        self.state = AgentState.DONE
        
        return {
            "agent": self.name,
            "query": query,
            "iterations": iteration,
            "final_answer": final_answer or thought,
            "memory": self.memory.history
        }


class MultiAgentOrchestrator:
    """Orchestrates multiple agents working together."""
    
    def __init__(self):
        self.agents: Dict[str, Agent] = {}
    
    def register_agent(self, agent: Agent):
        """Register an agent."""
        self.agents[agent.name] = agent
    
    def route_query(self, query: str) -> Dict[str, Any]:
        """Route query to appropriate agent(s)."""
        # Simplified routing: use all agents
        results = {}
        for agent_name, agent in self.agents.items():
            results[agent_name] = agent.run(query)
        return results
