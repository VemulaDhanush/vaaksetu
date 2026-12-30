"""One-command launcher for the VaakSetu colorful web portal (FastAPI/Starlette + Uvicorn)."""

import threading
import time
import webbrowser

import uvicorn


def _open_browser() -> None:
    time.sleep(1.5)
    webbrowser.open("http://localhost:8000")


if __name__ == "__main__":
    print("Starting VaakSetu Web Portal at http://localhost:8000 ...")
    threading.Thread(target=_open_browser, daemon=True).start()
    uvicorn.run("api.server:app", host="127.0.0.1", port=8000, reload=False)
