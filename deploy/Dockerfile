FROM caddy:2.10.2-alpine AS proxy
FROM ghcr.io/astral-sh/uv:0.9.18 AS uv
FROM python:3.13-slim
COPY --from=proxy /usr/bin/caddy /usr/local/bin/caddy
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && useradd -m -u 1000 user
WORKDIR /home/user/app
COPY requirements.txt .
RUN uv pip install --system --no-cache -r requirements.txt
COPY --chown=user . .
USER user
ENV PORT=7860 APP_MODE=all OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 SCORE_LOG=/dev/null
EXPOSE 7860
CMD ["bash", "start.sh"]
