"""AI client for DeepSeek API (OpenAI-compatible)."""
import json
from loguru import logger

class AIClient:
    def __init__(self, api_key="", base_url="https://api.deepseek.com", model="deepseek-flash", max_retries=3):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=20,
                             max_retries=max(0, max_retries - 1))
        self.model = model

    def chat(self, system_prompt, user_message, temperature=0.7, max_tokens=1536):
        msgs = [{"role":"system","content":system_prompt},{"role":"user","content":user_message}]
        from openai import AuthenticationError, OpenAIError
        try:
            resp = self.client.chat.completions.create(
                model=self.model, messages=msgs, temperature=temperature,
                max_tokens=max_tokens, extra_body={"thinking": {"type": "disabled"}},
            )
            if resp.choices and resp.choices[0].message.content:
                return resp.choices[0].message.content
            return "DeepSeek 本次没有返回正文，请重试。"
        except AuthenticationError:
            return "DeepSeek 鉴权失败，请检查侧栏的 API Key。"
        except OpenAIError as exc:
            logger.warning(f"DeepSeek 请求失败: {type(exc).__name__} HTTP {getattr(exc, 'status_code', '-')}")
            return "DeepSeek 暂时无法完成请求，请稍后重试。"

    def ask_json(self, system_prompt, user_message, temperature=0.3):
        reply = self.chat(system_prompt + "\nReturn ONLY valid JSON.", user_message, temperature)
        try:
            if "```json" in reply: reply = reply.split("```json")[1].split("```")[0]
            elif "```" in reply: reply = reply.split("```")[1].split("```")[0]
            return json.loads(reply.strip())
        except Exception:
            logger.debug(f"JSON parse failed on AI reply, returning raw")
            return {"raw": reply}
