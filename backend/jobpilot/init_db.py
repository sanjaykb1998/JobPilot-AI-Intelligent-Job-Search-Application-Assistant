from jobpilot import models  # noqa: F401
from jobpilot.config import load_local_env
from jobpilot.database import Base, configured_engine


def main() -> None:
    load_local_env()
    engine = configured_engine()
    if engine is None:
        raise SystemExit("Set DATABASE_URL before initializing the database.")
    try:
        Base.metadata.create_all(engine)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
