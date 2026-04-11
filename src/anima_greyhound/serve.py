"""Module entrypoint: ``python -m anima_greyhound.serve``.

Delegates straight to :func:`anima_greyhound.api.main` so the Docker image
can serve the FastAPI app with a single command.
"""

from .api import main


if __name__ == "__main__":
    main()
