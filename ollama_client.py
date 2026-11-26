"""
Ollama Client Wrapper for DocuMind AI.
Provides model discovery, streaming chat completion, embeddings, model pull, and health checks.
"""

import os
from typing import List, Dict, Any, Generator, Optional
import requests
import json

DEFAULT_OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


class OllamaClient:
    def __init__(self, host: str = DEFAULT_OLLAMA_HOST):
        self.host = host.rstrip("/")
        self._cached_models: List[str] = []

    def check_connection(self) -> Dict[str, Any]:
        """
        Check if Ollama service is reachable.
        Returns:
            dict: {"connected": bool, "message": str, "version": str}
        """
        try:
            resp = requests.get(f"{self.host}/api/version", timeout=3)
            if resp.status_code == 200:
                data = resp.json()
                return {
                    "connected": True,
                    "message": "Connected to Ollama",
                    "version": data.get("version", "unknown")
                }
            return {
                "connected": False,
                "message": f"Ollama returned HTTP status {resp.status_code}",
                "version": ""
            }
        except requests.exceptions.ConnectionError:
            return {
                "connected": False,
                "message": "Cannot reach Ollama at " + self.host + ". Is Ollama running?",
                "version": ""
            }
        except Exception as e:
            return {
                "connected": False,
                "message": f"Connection error: {e}",
                "version": ""
            }

    def list_models(self) -> List[str]:
        """
        Retrieve list of locally installed Ollama models.
        """
        try:
            resp = requests.get(f"{self.host}/api/tags", timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                models = [m.get("name") for m in data.get("models", []) if "name" in m]
                self._cached_models = models
                return models
            return []
        except Exception:
            try:
                import ollama
                resp = ollama.list()
                models = [m["name"] for m in resp.get("models", [])]
                self._cached_models = models
                return models
            except Exception:
                return self._cached_models

    def pull_model(self, model_name: str) -> Generator[Dict[str, Any], None, None]:
        """
        Pull/download a model from the Ollama library with streaming progress.
        Yields status dicts, e.g. {"status": "downloading ...", "completed": ..., "total": ...}
        """
        try:
            resp = requests.post(
                f"{self.host}/api/pull",
                json={"name": model_name.strip()},
                stream=True,
                timeout=900
            )
            for line in resp.iter_lines():
                if line:
                    data = json.loads(line.decode("utf-8"))
                    yield data
        except Exception as e:
            yield {"status": f"Error: {e}", "error": str(e)}

    def get_embedding(self, text: str, model: str = "nomic-embed-text") -> Optional[List[float]]:
        """
        Generate embedding vector for a given text.
        """
        try:
            resp = requests.post(
                f"{self.host}/api/embeddings",
                json={"model": model, "prompt": text},
                timeout=30
            )
            if resp.status_code == 200:
                return resp.json().get("embedding")
        except Exception:
            pass
        return None

    def stream_chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        top_p: float = 0.9,
        system_prompt: Optional[str] = None
    ) -> Generator[str, None, None]:
        """
        Stream chat response from Ollama.
        Yields chunk tokens as they are received.
        """
        formatted_messages = []
        if system_prompt:
            formatted_messages.append({"role": "system", "content": system_prompt})
        formatted_messages.extend(messages)

        payload = {
            "model": model,
            "messages": formatted_messages,
            "stream": True,
            "options": {
                "temperature": temperature,
                "top_p": top_p
            }
        }

        try:
            response = requests.post(
                f"{self.host}/api/chat",
                json=payload,
                stream=True,
                timeout=180
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    decoded = line.decode("utf-8")
                    data = json.loads(decoded)
                    chunk = data.get("message", {}).get("content", "")
                    if chunk:
                        yield chunk
                    if data.get("done", False):
                        break

        except requests.exceptions.RequestException as e:
            yield f"\n\n[Error communicating with Ollama: {e}]"
