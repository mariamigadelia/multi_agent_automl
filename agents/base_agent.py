from abc import ABC, abstractmethod
import json
from openai import OpenAI
import os


class BaseAgent(ABC):
    """Base class for all agents"""

    def __init__(self, name: str, system_prompt: str, logger, tools):
        self.name = name
        self.system_prompt = system_prompt
        self.logger = logger
        self.tools = tools
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = "gpt-4o-mini"  # Using GPT-4 for better reasoning

    def call_llm(self, user_prompt: str, temperature: float = 0.7) -> dict:
        """Calls the LLM with the system and user prompts"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=temperature,
                response_format={"type": "json_object"}
            )

            content = response.choices[0].message.content
            return json.loads(content)

        except json.JSONDecodeError as e:
            self.logger.logger.error(f"Failed to parse LLM response: {e}")
            return {"error": "Failed to parse LLM response", "raw_response": content}
        except Exception as e:
            self.logger.logger.error(f"LLM call failed: {e}")
            return {"error": str(e)}

    @abstractmethod
    def execute(self, *args, **kwargs):
        """Each agent must implement its execution logic"""
        pass

    def log_action(self, action: str, details: str):
        """Logs an action taken by the agent"""
        self.logger.log_agent_action(self.name, action, details)