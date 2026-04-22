"""Run batch inference against a local Ollama HTTP server."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Sequence, Tuple

import requests


DEFAULT_MODEL = "qwen2.5:0.5b"
DEFAULT_HOST = "http://localhost:11434"
DEFAULT_REPORT_PATH = Path("reports/ollama_inference_report.md")
DEFAULT_TIMEOUT_SECONDS = 120
DEFAULT_PROMPTS: List[str] = [
    "Объясни простыми словами, что такое нейронная сеть.",
    "Напиши короткий план изучения Python на 2 недели.",
    "Придумай 3 идеи для pet-проекта по машинному обучению.",
    "Суммаризируй: ИИ помогает автоматизировать рутинные задачи в бизнесе.",
    "Какие плюсы и минусы удаленной работы? Ответ в 4 пунктах.",
    "Переведи на английский: Сегодня хорошая погода для прогулки.",
    "Сгенерируй вежливое письмо преподавателю о переносе дедлайна.",
    "Дай 5 советов, как подготовиться к техническому собеседованию.",
    "Придумай аналогию, объясняющую overfitting.",
    "Составь список из 5 вопросов для интервью с data scientist.",
]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the inference run."""
    parser = argparse.ArgumentParser(
        description="Send 10 prompts to Ollama model and save markdown report."
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="Base URL for Ollama server, e.g. http://localhost:11434",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Model name available in Ollama (default: qwen2.5:0.5b).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="Timeout in seconds for each HTTP request.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_REPORT_PATH),
        help="Path to generated markdown report.",
    )
    return parser.parse_args()


def ensure_server_ready(session: requests.Session, host: str, timeout: int) -> None:
    """Check that Ollama server is reachable and responding to HTTP requests."""
    response = session.get(f"{host}/api/tags", timeout=timeout)
    response.raise_for_status()


def generate_once(
    session: requests.Session,
    host: str,
    model: str,
    prompt: str,
    timeout: int,
) -> str:
    """Request one non-streaming generation response from Ollama."""
    payload = {"model": model, "prompt": prompt, "stream": False}
    response = session.post(f"{host}/api/generate", json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    return str(data.get("response", "")).strip()


def run_batch_inference(
    session: requests.Session,
    host: str,
    model: str,
    prompts: Sequence[str],
    timeout: int,
) -> List[Tuple[str, str]]:
    """Run inference for all prompts and return prompt/answer pairs."""
    results: List[Tuple[str, str]] = []
    for prompt in prompts:
        answer = generate_once(
            session=session,
            host=host,
            model=model,
            prompt=prompt,
            timeout=timeout,
        )
        results.append((prompt, answer))
    return results


def escape_markdown_cell(text: str) -> str:
    """Escape text to keep markdown table cells on one line."""
    return text.replace("|", "\\|").replace("\n", "<br>")


def write_markdown_report(
    output_path: Path,
    model: str,
    host: str,
    results: Sequence[Tuple[str, str]],
) -> None:
    """Write inference results to a two-column markdown report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now().isoformat(timespec="seconds")
    lines = [
        "# Ollama Inference Report",
        "",
        f"- Model: `{model}`",
        f"- Host: `{host}`",
        f"- Generated at: `{created_at}`",
        "",
        "| Запрос к LLM | Вывод LLM |",
        "| --- | --- |",
    ]

    for prompt, answer in results:
        lines.append(f"| {escape_markdown_cell(prompt)} | {escape_markdown_cell(answer)} |")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Execute Ollama batch inference and save the markdown report."""
    args = parse_args()
    output_path = Path(args.output)
    prompts = DEFAULT_PROMPTS[:10]
    session = requests.Session()

    try:
        ensure_server_ready(session=session, host=args.host, timeout=args.timeout)
        results = run_batch_inference(
            session=session,
            host=args.host,
            model=args.model,
            prompts=prompts,
            timeout=args.timeout,
        )
    except requests.RequestException as error:
        raise SystemExit(f"Ollama request failed: {error}") from error
    finally:
        session.close()

    write_markdown_report(
        output_path=output_path,
        model=args.model,
        host=args.host,
        results=results,
    )
    print(f"Generated report with {len(results)} rows: {output_path}")


if __name__ == "__main__":
    main()
