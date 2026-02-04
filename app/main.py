import argparse
import os
from pathlib import Path
import json
from typing import Any
import subprocess

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


TOOLS: list[Any] = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read and return the contents of a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file to read"
                    }
                },
                "required": ["file_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write content to a file",
            "parameters": {
                "type": "object",
                "required": ["file_path", "content"],
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path of the file to write to"
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write to the file"
                    }
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a shell command",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command to execute"
                    }
                }
            }
        }
    }
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    messages: list[Any] = [{"role": "user", "content": args.p}]

    while True:
        chat = client.chat.completions.create(
                model="anthropic/claude-haiku-4.5",
                messages=messages,
                tools=TOOLS
            )

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        message: Any = chat.choices[0].message
        messages.append(message)
        if not message.tool_calls:
            print(chat.choices[0].message.content)
            break
        else:
            for tool_call in message.tool_calls:
                tool_call_id = tool_call.id
                if tool_call.function.name == "Read":
                    args = tool_call.function.arguments
                    args = json.loads(args)
                    file_path = args["file_path"]
                    text = Path(file_path).read_text()
                    new_message: Any = {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": text
                    }
                    messages.append(new_message)
                elif tool_call.function.name == "Write":
                    args = tool_call.function.arguments
                    args = json.loads(args)
                    file_path = args["file_path"]
                    content = args["content"]
                    text = Path(file_path).write_text(content)
                    new_message: Any = {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": "Created the file"
                    }
                    messages.append(new_message)
                elif tool_call.function.name == "Bash":
                    args = tool_call.function.arguments
                    args = json.loads(args)
                    command = args["command"].split()
                    result = subprocess.run(command, capture_output=True, text=True)
                    new_message: Any = {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": f"{result.stdout} {result.stderr}"
                    }
                    messages.append(new_message)
                else:
                    raise RuntimeError("unsupported tool")


if __name__ == "__main__":
    main()
