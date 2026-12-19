"""One explicitly configured desktop chat session. No credentials on disk."""
import os
import re
from urllib.parse import urlsplit

from pydantic import SecretStr

from jev_rag.llm.structured import StructuredOutputPolicy

FORMATS = {"Chat Completions": "chat_completions", "Responses": "responses", "Messages": "anthropic_messages"}
KEY = "WIKI_SESSION_KEY"
BINDING = "WIKI_SESSION_GRANT"


def validate_profile(protocol, base, model):
    if protocol not in FORMATS.values():
        raise ValueError("请选择支持的接口类型。")
    base = base.strip().rstrip("/")
    model = model.strip()
    try:
        url = urlsplit(base)
        host, port = url.hostname, url.port
    except ValueError:
        raise ValueError("请核对 HTTPS 基址。") from None
    if (not host or not re.fullmatch(r"https://[a-zA-Z0-9.-]+(?::[0-9]{1,5})?(?:/[a-zA-Z0-9._-]+)*", base)
            or port == 0 or len(base) > 240 or "." not in host
            or any(not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", x) for x in host.split("."))
            or not host.split(".")[-1].isalpha() or host.endswith((".local", ".localhost"))
            or any(p in (".", "..") for p in url.path.split("/"))
            or base.lower().endswith(("/responses", "/messages", "/chat/completions"))):
        raise ValueError("请填写服务商的 HTTPS 基址，去掉请求路径、账号、参数和密钥。")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,95}", model):
        raise ValueError("请填写有效的模型名称。")
    if re.search(r"(?:^|[/.-])(?:sk-|ghp_|github_pat_)", base + "/" + model, re.I):
        raise ValueError("请只在密钥栏填写密钥。")
    if host == "api.deepseek.com" and model != "deepseek-flash":
        raise ValueError("此项目在 DeepSeek 官方地址仅支持 deepseek-flash。")
    if protocol == "anthropic_messages" and base.endswith("/v1"):
        base = base[:-3]
    return dict(protocol=protocol, base=base, model=model)


def validate_key(profile, secret):
    token = secret.strip()
    if not re.fullmatch(r"[!-~]{8,4096}", token) or any(token in s for s in profile.values()):
        raise ValueError("请只在密钥栏填写有效的 API 密钥，不要包含空格。")
    return SecretStr(token)


def configure(config, grant, *, research=False):
    profile = grant.get("user_model")
    if profile is None:
        return config
    if research or grant.get("product_api_format") or grant.get("carry_forward"):
        raise ValueError("custom service requires a fresh desktop chat session")
    p = validate_profile(**profile)
    if profile != p:
        raise ValueError("unexpected model settings")
    llm = config.llm.model_copy(update=dict(
        provider="user-session", base_url=p["base"], model=p["model"], strong_model=p["model"],
        api_format=p["protocol"], fast_reasoning_effort=None, strong_reasoning_effort=None))
    return config.model_copy(update=dict(llm=llm, structured_output=StructuredOutputPolicy(responses_format="json_object")))


def session_environment(grant):
    key = os.environ.pop(KEY, "")
    binding = os.environ.pop(BINDING, "")
    if "user_model" not in grant:
        if key or binding:
            raise ValueError("unexpected desktop credentials")
        return os.environ
    if not binding or binding != grant["authorization_sha256"]:
        raise ValueError("desktop profile changed")
    secret = validate_key(grant["user_model"], key)
    return {**os.environ, KEY: secret.get_secret_value()}


def model_fields(st, *, preview=False):
    st.subheader("模型接口")
    st.caption("仅用于电脑端研究对话。密钥仅本次有效，不写入项目文件。")
    protocol = st.selectbox("接口类型", list(FORMATS))
    base = st.text_input("HTTPS 基址", placeholder="https://api.example.com/v1")
    st.caption("请核对服务商域名。只填基址，程序会补上 /chat/completions、/responses 或 /v1/messages。")
    model = st.text_input("模型名称", placeholder="填写服务商提供的模型 ID")
    secret = st.text_input("API 密钥", type="password", autocomplete="off",
                           placeholder="预览请用模拟值" if preview else "填写该服务商的密钥")
    st.caption("发送问题后，所选服务商可收到问题和获准的资料。不要提交私密内容。")
    return FORMATS[protocol], base, model, secret
