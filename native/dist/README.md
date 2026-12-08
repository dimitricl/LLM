# TinyLLM v9, native engine (Apple Silicon)

Needs macOS 14+ and any Python 3 (standard library only, nothing to install).

```bash
xattr -dr com.apple.quarantine .   # only if the zip came through AirDrop or a browser
./run.sh                           # server on http://127.0.0.1:8080
./test.sh                          # memory and speed measurement
```

OpenAI-compatible: `POST /v1/chat/completions`, `GET /v1/models`, `GET /health`.

An 86.5 M parameter home-made model: facts and arithmetic are often wrong. Do not rely on its answers.
