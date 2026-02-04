import argparse
import os
from pathlib import Path
import sys
import json
from typing import Any

from openai import OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessage, ChatCompletionMessageParam, ChatCompletionToolUnionParam
from pydantic import JsonValue

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


TOOLS: ChatCompletionToolUnionParam = {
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
        }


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
                tools=[TOOLS]
            )

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        message: ChatCompletionMessage = chat.choices[0].message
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
                    new_message: ChatCompletionMessageParam = {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": text
                    }
                    messages.append(new_message)


if __name__ == "__main__":
    main()
