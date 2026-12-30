import asyncio

from jobpilot import __main__ as launcher


def test_launcher_uses_a_selector_loop(monkeypatch):
    observed = []

    class Server:
        def __init__(self, config):
            pass

        async def serve(self):
            observed.append(asyncio.get_running_loop())

    monkeypatch.setattr(launcher.uvicorn, "Server", Server)
    monkeypatch.setattr(launcher, "load_local_env", lambda: None)
    launcher.main()
    assert isinstance(observed[0], asyncio.SelectorEventLoop)
