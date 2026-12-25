# syntax=docker/dockerfile:1
# vLLM CPU server with the model inside the image, so a cold start on Azure does not
# depend on Hugging Face. Used unchanged on the laptop, in CI and on Azure.
FROM python:3.12-slim-trixie@sha256:aa943ce411423c7582288f18707ff66eddcbaeb510502d747a72aeb34f30d159 AS model
ARG MODEL_REVISION=main
RUN pip install --no-cache-dir huggingface_hub \
 && python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-0.6B', revision='${MODEL_REVISION}', local_dir='/model')" \
 && rm -rf /model/.cache

FROM vllm/vllm-openai-cpu:v0.36.0-x86_64
COPY --from=model /model /models/qwen3-0.6b

# "auto" keeps one core for the web server. With only 2 vCPUs that is half the machine.
ENV HF_HUB_OFFLINE=1 \
    VLLM_CPU_OMP_THREADS_BIND=nobind \
    OMP_NUM_THREADS=2

EXPOSE 8000
ENTRYPOINT ["vllm", "serve"]
# --enforce-eager skips torch.compile, which took minutes at startup on a CPU without
# AVX-512. With scale to zero, every cold start would pay for it.
# Sized for 4 GiB: about 1.5 GB of weights (0.75B parameters x 2 bytes) + 0.5 GiB KV cache.
CMD ["/models/qwen3-0.6b", \
     "--served-model-name", "qwen3-0.6b", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--dtype", "bfloat16", \
     "--max-model-len", "2048", \
     "--max-num-seqs", "4", \
     "--enforce-eager", \
     "--kv-cache-memory-bytes", "536870912", \
     "--enable-auto-tool-choice", "--tool-call-parser", "hermes"]
