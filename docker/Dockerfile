FROM anima-base:wave10
WORKDIR /app
COPY . .
RUN uv pip install --system -e .
CMD ["python", "-m", "anima_greyhound", "--dry-run"]
