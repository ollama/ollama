---
name: setup-acp
description: Configure an editor or another ACP client to run Ollama as an Agent Client Protocol agent.
---
Identify the user's client, chosen model and configuration location. Inspect its existing configuration before editing it. Preserve other agents and settings.

Configure an external stdio agent with executable `ollama` and arguments `["run", "-x", "MODEL", "--acp"]`, replacing MODEL with an installed tool-capable model. Use an absolute executable path if the editor doesn't inherit the shell PATH. Keep stdin and stdout exclusively for ACP traffic.

MCP servers for ACP come from the client. Do not copy credentials into the editor. Validate the configuration and have the client open a fresh session and run a read-only smoke task.
