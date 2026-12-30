import asyncio

import uvicorn

from jobpilot.config import load_local_env


def main() -> None:
    load_local_env()
    config = uvicorn.Config("jobpilot.main:app", host="127.0.0.1", port=8000, loop="none")
    server = uvicorn.Server(config)
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(server.serve())


if __name__ == "__main__":
    main()
