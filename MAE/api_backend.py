"""
LLM API 后端封装模块

提供统一的 APIBackend 接口，用于与各类大语言模型服务交互。
"""

from langchain.chat_models import init_chat_model


class APIBackend:
    """
    大语言模型 API 后端封装类

    通过 LangChain 的 init_chat_model 统一调用不同厂商的 LLM API，
    目前支持 deepseek-chat、gpt-4 等兼容 OpenAI 接口的模型。

    Args:
        model_name: 模型名称，例如 "deepseek-chat"
        api_key: API 密钥
        temperature: 采样温度，默认 0.7（越低越稳定）
    """

    def __init__(self, model_name: str, api_key: str, temperature: float = 0.7):
        self.model = init_chat_model(
            model=model_name,
            api_key=api_key,
            temperature=temperature,
        )

    def get_response(self, prompt: str) -> str:
        """
        向 LLM 发送单轮文本请求并返回文本回复

        Args:
            prompt: 输入提示文本

        Returns:
            LLM 生成的回复文本
        """
        response = self.model.invoke(prompt)
        return response.text()
