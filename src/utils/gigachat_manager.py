import os
import json
from typing import Any, List

import json_repair

from rich.console import Console
from langchain_gigachat.chat_models import GigaChat
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from rich.panel import Panel
from dotenv import load_dotenv

console = Console()


class GigaChatManager:
    def __init__(self, system_prompt: str = "You are a helpful AI assistant."):
        load_dotenv()
        credentials = os.getenv("GIGACHAT_CREDENTIALS")
        scope = os.getenv("GIGACHAT_SCOPE")
        if not credentials or not scope:
            raise ValueError(
                "Missing GigaChat auth settings. Set GIGACHAT_CREDENTIALS and "
                "GIGACHAT_SCOPE in environment variables or .env file."
            )

        self.llm = GigaChat(
            credentials=credentials,
            scope=scope,
            model="GigaChat-2-Max",
            verify_ssl_certs=False,
            streaming=False,
            timeout=20000,
        )
        self.system_prompt = system_prompt
        self.history: List[BaseMessage] = [SystemMessage(content=system_prompt)]
        
        console.print("[bold green]GigaChatManager initialized.[/bold green]")

    def ask(self, prompt: str, use_history: bool = True, json: bool = False) -> str:
        """
        Sends a request to GigaChat. 
        If use_history=True, the request is added to the conversation history.
        """
        console.print("\n[bold blue]Sending request to GigaChat...[/bold blue]")
        
        # console.print(f"[italic grey]Prompt fragment: {prompt[:150]}...[/italic grey]")

        user_message = HumanMessage(content=prompt)
        
        messages_to_send = self.history + [user_message] if use_history else [SystemMessage(content=self.system_prompt), user_message]

        console.print("\n[bold blue]Sending request to GigaChat...[/bold blue]")
        console.print(Panel(prompt, title="[bold cyan]Prompt fragment:[/bold cyan]", border_style="cyan"))

        try:
            response = self.llm.invoke(messages_to_send)
            answer = response.content

            if use_history:
                self.history.append(user_message)
                self.history.append(AIMessage(content=answer))

            console.print(Panel(answer, title="[bold cyan]GigaChat Response[/bold cyan]", border_style="cyan"))
            
            if json:
                return self._str_to_json(answer)

            return answer

        except Exception as e:
            console.print(f"[bold red]Error calling GigaChat:[/bold red] {e}")
            return f"Error: {str(e)}"

    @staticmethod
    def _strip_markdown_json_fence(text: str) -> str:
        """Убирает обёртку ``` / ```json … ```, которую часто добавляет модель."""
        t = text.strip()
        if not t.startswith("```"):
            return t
        lines = t.splitlines()
        if not lines:
            return t
        if lines[0].strip().startswith("```"):
            lines = lines[1:]
        while lines and lines[-1].strip() == "":
            lines.pop()
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()

    @staticmethod
    def _normalize_python_literals(text: str) -> str:
        """Меняет bare `None`/`True`/`False` на JSON-аналоги, не трогая строки."""
        replacements = {
            "None": "null",
            "True": "true",
            "False": "false",
        }
        result: list[str] = []
        token: list[str] = []
        quote_char = None
        escaped = False

        for ch in text:
            if quote_char is not None:
                result.append(ch)
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == quote_char:
                    quote_char = None
                continue

            if ch in {"'", '"'}:
                if token:
                    word = "".join(token)
                    result.append(replacements.get(word, word))
                    token.clear()
                quote_char = ch
                result.append(ch)
                continue

            if ch.isalpha():
                token.append(ch)
                continue

            if token:
                word = "".join(token)
                result.append(replacements.get(word, word))
                token.clear()
            result.append(ch)

        if token:
            word = "".join(token)
            result.append(replacements.get(word, word))

        return "".join(result)

    @staticmethod
    def _parse_llm_json_object(text: str) -> dict[str, Any]:
        """
        Парсит JSON из ответа LLM. Код в строковых полях часто ломает строгий JSON
        (например \\' вместо корректного экранирования) — тогда используем json-repair.
        """
        raw = GigaChatManager._normalize_python_literals(
            GigaChatManager._strip_markdown_json_fence(text)
        )

        try:
            out = json.loads(raw)
        except json.JSONDecodeError:
            out = json_repair.loads(raw)

        if not isinstance(out, dict):
            raise ValueError(f"Expected JSON object, got {type(out).__name__}")
        return out

    def _str_to_json(self, answer: str) -> dict[str, Any]:
        """Превращает сырой ответ модели в dict (объект JSON)."""
        return self._parse_llm_json_object(answer)

    def reset_context(self):
        """Clears the conversation history, keeping only the system prompt."""
        self.history = [SystemMessage(content=self.system_prompt)]
        console.print("[bold yellow]Conversation context reset.[/bold yellow]")

    def update_system_prompt(self, new_prompt: str):
        """Changes the system role and resets the context."""
        self.system_prompt = new_prompt
        self.reset_context()
        console.print(f"[bold magenta]System prompt updated.[/bold magenta]")


if __name__ == "__main__":
    manager = GigaChatManager()
    while True:
        prompt = input("Enter your prompt: ")
        if prompt.lower() == "exit":
            break
        answer = manager.ask(prompt)
        print(answer)
