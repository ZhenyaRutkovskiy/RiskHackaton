from pathlib import Path


class PromtManager:
    """Loads prompt files from the project's `promts/` directory."""

    def __init__(self, prompts_dir: str | Path | None = None):
        base_dir = Path(__file__).resolve().parents[2]
        self.prompts_dir = Path(prompts_dir) if prompts_dir else base_dir / "promts"

    def list_promts(self) -> list[str]:
        """Returns file names available in the prompts directory."""
        if not self.prompts_dir.exists():
            return []

        return sorted(
            file.name for file in self.prompts_dir.iterdir() if file.is_file()
        )

    def get_promt(self, file_name: str, encoding: str = "utf-8") -> str:
        """Reads a prompt file and returns it as a plain string."""
        prompt_path = self.prompts_dir / file_name

        if not prompt_path.exists():
            raise FileNotFoundError(
                f"Prompt file not found: {prompt_path}. "
                f"Available: {self.list_promts()}"
            )

        return prompt_path.read_text(encoding=encoding).strip()

    def build_prompt(self, system_prompt: str, *user_prompts: str) -> str:
        return f"SYSTEM PROMPT:\n{system_prompt}\n\nUSER PROMPTS:\n{'\n'.join(user_prompts)}"


    def get_prompt(self, file_name: str, encoding: str = "utf-8") -> str:
        return self.get_promt(file_name, encoding)
