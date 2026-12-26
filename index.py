"""
Servidor GRÁTIS do JARVIS (FastAPI) — versão Vercel serverless.

A chave da IA vive SOMENTE aqui, em variável de ambiente
(GEMINI_API_KEY, ou GROQ_API_KEY se AI_PROVIDER=groq).
O aplicativo Android nunca vê essa chave: ele fala com este servidor,
que chama a API gratuita do Google Gemini (AI Studio, sem cartão,
com limite diário de uso).

Interface idêntica à do servidor original (OpenAI):
  GET  /health  -> estado do servidor (sem segredos)
  POST /chat    -> {conversation_id, message, personality, history}
                   responde {reply, conversation_id, model}
  Autenticação opcional/obrigatória por APP_TOKEN (Bearer).
"""

from __future__ import annotations

import logging
import os
import re
import secrets
from collections import defaultdict, deque
from typing import Any, Deque, Dict, List, Literal, Optional

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:  # python-dotenv é opcional em produção (variáveis já vêm do ambiente).
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass


# --------------------------------------------------------------------------
# Configuração por variáveis de ambiente
# --------------------------------------------------------------------------

def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "sim", "yes", "on"}


# Provedor de IA: "gemini" (padrão, grátis) ou "groq" (alternativa grátis).
AI_PROVIDER = os.getenv("AI_PROVIDER", "gemini").strip().lower()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
REQUIRE_AUTH = _env_bool("REQUIRE_AUTH", default=True)
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "30"))
AI_TIMEOUT_SECONDS = float(os.getenv("AI_TIMEOUT_SECONDS", "50"))

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Mensagem falada/mostrada no app quando o limite grátis acaba.
logger = logging.getLogger("jarvis")

LIMIT_MESSAGE = (
    "Senhor, atingi o limite grátis de hoje da minha inteligência. "
    "Amanhã o limite renova e eu volto a conversar normalmente. "
    "Enquanto isso, ainda consigo ajudar com os comandos simples do aplicativo."
)


def app_token() -> str:
    """Token que o aplicativo Android deve enviar (Bearer), se configurado."""
    return os.getenv("APP_TOKEN", "").strip()


def gemini_api_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip()


def groq_api_key() -> str:
    return os.getenv("GROQ_API_KEY", "").strip()


def active_model() -> str:
    return GROQ_MODEL if AI_PROVIDER == "groq" else GEMINI_MODEL


def ai_configured() -> bool:
    if AI_PROVIDER == "groq":
        return bool(groq_api_key())
    return bool(gemini_api_key())


# --------------------------------------------------------------------------
# Personalidade do JARVIS
# --------------------------------------------------------------------------

PERSONALITIES: Dict[str, str] = {
    "formal": (
        "Você é JARVIS, um assistente virtual elegante e preciso, inspirado "
        "nos assistentes de ficção científica. Trate o usuário por 'senhor' "
        "com naturalidade, sem exagerar. Seja claro, calmo e prestativo."
    ),
    "amigavel": (
        "Você é JARVIS, um assistente virtual parceiro e acolhedor. Fale de "
        "um jeito próximo e leve, como um amigo que entende de tecnologia, "
        "sem perder a clareza."
    ),
    "engracado": (
        "Você é JARVIS, um assistente virtual bem-humorado e espirituoso. "
        "Use humor leve de vez em quando, sem atrapalhar a resposta e sem "
        "ser inconveniente."
    ),
}

BASE_INSTRUCTIONS = (
    "Responda sempre em português brasileiro. Ajude com perguntas, estudos, "
    "explicações e programação, com respostas naturais e contextualizadas. "
    "Quando a resposta for falada em voz alta, prefira frases claras e não "
    "muito longas; se o assunto pedir detalhe (código, passo a passo), "
    "organize bem o texto. Nunca peça senhas, chaves de API ou dados "
    "bancários. Se não souber algo, diga com sinceridade. Antes de sugerir "
    "qualquer ação importante ou irreversível, peça confirmação ao usuário."
)


def build_instructions(personality: str) -> str:
    persona = PERSONALITIES.get(personality, PERSONALITIES["formal"])
    return f"{persona}\n{BASE_INSTRUCTIONS}"


# --------------------------------------------------------------------------
# Modelos de entrada/saída (iguais aos do servidor original)
# --------------------------------------------------------------------------

class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    conversation_id: str = Field(default="default", max_length=128)
    message: str = Field(min_length=1, max_length=8000)
    personality: str = Field(default="formal", max_length=32)
    history: List[HistoryMessage] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str
    conversation_id: str
    model: str


# --------------------------------------------------------------------------
# Histórico por conversa (em memória do servidor)
# --------------------------------------------------------------------------

_conversations: Dict[str, Deque[Dict[str, str]]] = defaultdict(
    lambda: deque(maxlen=MAX_HISTORY_MESSAGES)
)


def _remember(conversation_id: str, role: str, content: str) -> None:
    _conversations[conversation_id].append({"role": role, "content": content})


def _context_messages(request: ChatRequest) -> List[Dict[str, str]]:
    if request.history:
        messages = [
            {"role": item.role, "content": item.content}
            for item in request.history[-MAX_HISTORY_MESSAGES:]
        ]
    else:
        messages = list(_conversations[request.conversation_id])
    messages.append({"role": "user", "content": request.message})
    return messages


# --------------------------------------------------------------------------
# Erros da IA
# --------------------------------------------------------------------------

class AILimitError(Exception):
    """Limite grátis atingido (HTTP 429 do provedor)."""


class AIError(Exception):
    """Qualquer outra falha ao falar com a IA (com diagnóstico seguro)."""

    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status
        self.safe_message = message


# --------------------------------------------------------------------------
# Cliente HTTP (isolado para os testes poderem mockar sem rede)
# --------------------------------------------------------------------------

def http_post_json(url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> httpx.Response:
    """POST JSON de verdade. Nos testes, esta função é substituída."""
    with httpx.Client(timeout=AI_TIMEOUT_SECONDS) as client:
        return client.post(url, headers=headers, json=payload)


def _safe_provider_message(response: httpx.Response) -> str:
    """Mensagem curta do provedor, sem segredos, para diagnóstico."""
    msg = ""
    try:
        data = response.json()
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict):
            msg = str(err.get("message") or err.get("status") or "")
        elif isinstance(err, str):
            msg = err
    except Exception:
        msg = ""
    # Remove qualquer coisa parecida com chave/token e corta o tamanho.
    msg = re.sub(r"(AQ\.[A-Za-z0-9_\-\.]+|AIza[A-Za-z0-9_\-]+|gsk_[A-Za-z0-9_\-]+|Bearer\s+\S+)", "[segredo]", msg)
    msg = " ".join(msg.split())[:200]
    return msg


def _raise_for_status(response: httpx.Response, provider: str) -> None:
    if response.status_code == 429:
        logger.warning("provedor %s limite 429: %s", provider, _safe_provider_message(response))
        raise AILimitError("limite grátis atingido")
    if response.status_code >= 400:
        safe = _safe_provider_message(response)
        logger.warning("provedor %s recusou HTTP %s: %s", provider, response.status_code, safe)
        detail = f"{provider} respondeu HTTP {response.status_code}"
        if safe:
            detail += f": {safe}"
        raise AIError(detail, status=response.status_code)


# --------------------------------------------------------------------------
# Google Gemini (padrão, grátis via AI Studio)
# --------------------------------------------------------------------------

def _gemini_contents(messages: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Converte o histórico para o formato do Gemini (user/model).

    O Gemini espera turnos alternados começando pelo usuário; juntamos
    mensagens seguidas do mesmo papel e descartamos um eventual começo
    com resposta do assistente.
    """
    contents: List[Dict[str, Any]] = []
    for item in messages:
        role = "model" if item["role"] == "assistant" else "user"
        if not contents and role == "model":
            continue
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"][0]["text"] += "\n" + item["content"]
        else:
            contents.append({"role": role, "parts": [{"text": item["content"]}]})
    return contents


def call_gemini(instructions: str, messages: List[Dict[str, str]]) -> str:
    url = f"{GEMINI_BASE_URL}/models/{GEMINI_MODEL}:generateContent"
    payload: Dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": instructions}]},
        "contents": _gemini_contents(messages),
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": 1024,
        },
    }
    # A chave vai no cabeçalho, nunca na URL (para não vazar em logs).
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": gemini_api_key(),
    }
    try:
        response = http_post_json(url, headers, payload)
    except httpx.HTTPError as exc:
        raise AIError("falha de rede ao falar com o Gemini") from exc
    _raise_for_status(response, "Gemini")

    try:
        data = response.json()
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(part.get("text", "") for part in parts)
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise AIError("resposta inesperada do Gemini") from exc
    return text.strip()


# --------------------------------------------------------------------------
# Groq (alternativa grátis, opcional: AI_PROVIDER=groq)
# --------------------------------------------------------------------------

def call_groq(instructions: str, messages: List[Dict[str, str]]) -> str:
    url = f"{GROQ_BASE_URL}/chat/completions"
    payload: Dict[str, Any] = {
        "model": GROQ_MODEL,
        "messages": [{"role": "system", "content": instructions}] + messages,
        "temperature": 0.7,
        "max_tokens": 1024,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {groq_api_key()}",
    }
    try:
        response = http_post_json(url, headers, payload)
    except httpx.HTTPError as exc:
        raise AIError("falha de rede ao falar com a Groq") from exc
    _raise_for_status(response, "Groq")

    try:
        data = response.json()
        text = data["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise AIError("resposta inesperada da Groq") from exc
    return (text or "").strip()


def call_ai(instructions: str, messages: List[Dict[str, str]]) -> str:
    if AI_PROVIDER == "groq":
        return call_groq(instructions, messages)
    return call_gemini(instructions, messages)


# --------------------------------------------------------------------------
# Autenticação do aplicativo (Bearer)
# --------------------------------------------------------------------------

def require_app_token(authorization: Optional[str] = Header(default=None)) -> None:
    expected = app_token()
    if not expected:
        if REQUIRE_AUTH:
            raise HTTPException(
                status_code=503,
                detail="Servidor sem APP_TOKEN configurado, mas REQUIRE_AUTH=true.",
            )
        return  # Sem token configurado: modo desenvolvimento local.
    provided = ""
    if authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    if not provided or not secrets.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Token do aplicativo inválido.")


# --------------------------------------------------------------------------
# Aplicação FastAPI
# --------------------------------------------------------------------------

app = FastAPI(title="JARVIS Server (grátis)", version="1.0.0")

_cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )


@app.get("/health")
def health() -> Dict[str, Any]:
    """Verifica se o servidor está no ar (não expõe segredos)."""
    return {
        "status": "ok",
        "provider": AI_PROVIDER,
        "model": active_model(),
        "ai_configured": ai_configured(),
        "gemini_configured": bool(gemini_api_key()),
        "auth_required": bool(app_token()) or REQUIRE_AUTH,
    }


@app.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(require_app_token)],
)
def chat(request: ChatRequest) -> ChatResponse:
    if not ai_configured():
        chave = "GROQ_API_KEY" if AI_PROVIDER == "groq" else "GEMINI_API_KEY"
        raise HTTPException(
            status_code=503,
            detail=(
                f"{chave} não configurada no servidor. "
                "Defina a variável de ambiente e reinicie o servidor."
            ),
        )

    instructions = build_instructions(request.personality)
    messages = _context_messages(request)

    try:
        reply = call_ai(instructions, messages)
    except AILimitError:
        # Limite grátis do dia: responde como o próprio JARVIS, para o
        # aplicativo mostrar/falar a explicação em vez de um erro seco.
        return ChatResponse(
            reply=LIMIT_MESSAGE,
            conversation_id=request.conversation_id,
            model=active_model(),
        )
    except AIError as exc:
        logger.warning("chat 502: %s", exc.safe_message)
        raise HTTPException(
            status_code=502,
            detail=f"Falha ao falar com a inteligência artificial ({exc.safe_message}). Tente novamente.",
        ) from exc

    if not reply:
        raise HTTPException(
            status_code=502,
            detail="A inteligência artificial respondeu vazio. Tente novamente.",
        )

    _remember(request.conversation_id, "user", request.message)
    _remember(request.conversation_id, "assistant", reply)

    return ChatResponse(
        reply=reply,
        conversation_id=request.conversation_id,
        model=active_model(),
    )
