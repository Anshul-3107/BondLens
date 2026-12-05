FROM python:3.11.9-slim@sha256:8fb099199b9f2d70342674bd9dbccd3ed03a258f26bbd1d556822c6dfc60c317
WORKDIR /bondlens
COPY requirements*.txt ./
RUN python -m pip install --no-cache-dir --require-hashes -r requirements-dev.txt
COPY pyproject.toml SUBMISSION.md ./
COPY tests ./tests
COPY src ./src
COPY scripts ./scripts
CMD ["python", "-m", "pytest"]
