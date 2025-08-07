#!/usr/bin/env python3
"""
CLI chat client that talks to an MCP server and calls Composio tools
(e.g. Gmail) via the official `composio-client` package.

All configuration can live in a .env file:
    COMPOSIO_API_KEY=...
    MCP_URL=...
    LOG_LEVEL=INFO   (optional)
"""

# ----------------------------------------------------------- #
# 0️⃣  Imports – note the `load_dotenv` import
# ----------------------------------------------------------- #
import sys, os, json, asyncio, logging
from typing import List, Dict, Any

import httpx
from composio_client import Composio          # pip install composio-client
from dotenv import load_dotenv                # pip install python-dotenv
# ----------------------------------------------------------- #

# ----------------------------------------------------------- #
# 1️⃣  Load .env (automatically picks up a file named ".env")
# ----------------------------------------------------------- #
load_dotenv()   # <-- reads the file and populates os.getenv()
# ----------------------------------------------------------- #

def pp(obj: Any) -> str:               # pretty‑print helper
    return json.dumps(obj, indent=2, sort_keys=True)


# ----------------------------------------------------------- #
# 2️⃣  MCP wrapper (unchanged)
# ----------------------------------------------------------- #
class MCPClient:
    def __init__(self, base_url: str, http_timeout: float = 30.0):
        self.endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self.http = httpx.AsyncClient(timeout=http_timeout)

    async def chat(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        payload = {"messages": messages}
        resp = await self.http.post(self.endpoint, json=payload)
        resp.raise_for_status()
        return resp.json()

    async def aclose(self):
        await self.http.aclose()


# ----------------------------------------------------------- #
# 3️⃣  Core chat loop – now reads the API key from env
# ----------------------------------------------------------- #
class ChatRoom:
    def __init__(self, mcp_url: str, composio_key: str):
        self.mcp = MCPClient(mcp_url)
        self.composio = Composio(api_key=composio_key)
        self.messages: List[Dict[str, str]] = []
        self.logger = logging.getLogger("ChatRoom")

    async def run(self):
        print("\n--- Composio‑MCP Chat (type “exit” to quit) ---\n")
        try:
            while True:
                user = await self._ainput("👤 You: ")
                if user.lower() in {"exit", "quit"}:
                    break
                self.messages.append({"role": "user", "content": user})
                await self._process_mcp_response()
        finally:
            await self.mcp.aclose()

    async def _process_mcp_response(self):
        """Keep sending history until the LLM returns a plain assistant reply."""
        while True:
            self.logger.debug("→ Sending to MCP:\n%s", pp(self.messages))
            resp = await self.mcp.chat(self.messages)

            # Quick‑start spec => {"choices":[{"message":{...}}]}
            msg = resp.get("choices", [{}])[0].get("message", {})

            # -------------------------------------------------
            # 3a – plain assistant reply → print & store
            # -------------------------------------------------
            if not msg.get("toolCalls"):
                content = msg.get("content", "")
                print("\n🤖 Assistant:", content, "\n")
                self.messages.append({"role": "assistant", "content": content})
                break

            # -------------------------------------------------
            # 3b – tool calls → run via Composio
            # -------------------------------------------------
            for tc in msg["toolCalls"]:
                name = tc["name"]          # e.g. "gmail.send_email"
                args = tc.get("arguments", {})
                call_id = tc.get("id")

                self.logger.info("🔧 Running tool %s (id=%s) with %s",
                                 name, call_id, pp(args))

                try:
                    result = await self._run_composio_tool(name, args)
                    self.logger.info("✅ Tool %s succeeded", name)
                except Exception as e:
                    result = {"error": str(e)}
                    self.logger.error("❌ Tool %s failed → %s", name, e)

                # Append the tool result as a “tool” role message
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name,
                    "content": json.dumps(result)   # MCP expects a string
                })

            # Loop again – the LLM now sees the tool output.

    async def _run_composio_tool(self, name: str, args: Dict[str, Any]) -> Any:
        """
        Dispatch a tool call to the Composio SDK.
        The SDK exposes a dotted attribute for every tool, e.g.:

            composio.gmail.send_email(to="x@y.com", subject="Hi", body="…")
        """
        parts = name.split(".")
        if not parts:
            raise ValueError("Empty tool name")

        obj = self.composio
        for p in parts:
            if not hasattr(obj, p):
                raise AttributeError(f"Composio client has no attribute '{p}'")
            obj = getattr(obj, p)

        if not callable(obj):
            raise TypeError(f"Tool '{name}' is not callable")

        return await obj(**args)

    async def _ainput(self, prompt: str) -> str:
        return await asyncio.get_event_loop().run_in_executor(
            None, lambda: input(prompt)
        )


# ----------------------------------------------------------- #
# 4️⃣  Boiler‑plate entry point
# ----------------------------------------------------------- #
def configure_logging():
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s – %(message)s",
        datefmt="%H:%M:%S",
    )

def main():
    # -----------------------------------------------------------------
    # 4a – Resolve the MCP URL
    # -----------------------------------------------------------------
    # * Preferred: read it from the .env file (MCP_URL)
    # * Override: you can still pass it as the first CLI argument.
    # -----------------------------------------------------------------
    if len(sys.argv) > 1:
        mcp_url = sys.argv[1].strip()
    else:
        mcp_url = os.getenv("MCP_URL")
        if not mcp_url:
            print(
                "❌  MCP URL not supplied.\n"
                "Provide it as a command‑line argument or add it to .env as MCP_URL=…"
            )
            sys.exit(1)

    composio_key = os.getenv("COMPOSIO_API_KEY")
    if not composio_key:
        print(
            "❌  COMPOSIO_API_KEY not set.\n"
            "Add it to .env (COMPOSIO_API_KEY=…) or export it before running.\n"
        )
        sys.exit(1)

    configure_logging()
    logging.getLogger("main").info("Connecting to MCP: %s", mcp_url)

    chat = ChatRoom(mcp_url=mcp_url, composio_key=composio_key)

    try:
        asyncio.run(chat.run())
    except KeyboardInterrupt:
        print("\n👋 Bye!")
    except Exception as exc:
        logging.getLogger("main").exception("Fatal error: %s", exc)

if __name__ == "__main__":
    main()