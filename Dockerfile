FROM python:3.11-slim

WORKDIR /app

# Build from the working tree, NOT PyPI: installing vestige-robotics from PyPI here
# would silently pin the container to the last published release while running
# HEAD's server.py against it (a mismatch that broke /insert in the past).
# README.md must be copied because pyproject declares it as the package readme.
COPY pyproject.toml README.md ./
COPY vestige/ ./vestige/
RUN pip install --no-cache-dir . "fastapi[standard]>=0.100.0" "uvicorn[standard]>=0.24.0"

COPY server.py /app/server.py

ENV QDRANT_URL=http://qdrant:6333
ENV VESTIGE_VECTOR_SIZE=512
ENV VESTIGE_EPOCH_SIZE_MS=5000

EXPOSE 8000

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
