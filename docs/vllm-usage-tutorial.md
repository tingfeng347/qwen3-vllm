# vLLM 中文部署与推理教程

本文面向当前项目：在国内无科学上网服务器上，用 `uv`、vLLM 和本地模型目录部署 `Qwen/Qwen3-1.7B`，并通过 OpenAI 兼容接口进行推理。

参考来源：

- vLLM OpenAI Compatible Server: https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server
- vLLM Parallelism and Scaling: https://docs.vllm.ai/en/stable/serving/parallelism_scaling
- vLLM Offline Inference: https://docs.vllm.ai/en/stable/getting_started/quickstart
- vLLM Sampling Parameters: https://docs.vllm.ai/en/stable/api/vllm/sampling_params
- Qwen3 Hugging Face 模型页: https://huggingface.co/Qwen/Qwen3-1.7B

## 1. vLLM 是什么

vLLM 是一个高吞吐的大模型推理和服务框架，常见用途有两类：

1. 在线服务：启动一个 OpenAI 兼容 API 服务，业务系统通过 HTTP 调用 `/v1/chat/completions`、`/v1/completions` 等接口。
2. 离线推理：在 Python 脚本里直接加载模型，用 `LLM.generate()` 批量生成结果。

本项目主要使用第一种方式：`vllm serve` 启动 OpenAI 兼容服务。

## 2. 推荐目录结构

当前项目结构：

```text
qwen3-vllm/
├── .env
├── .env.example
├── pyproject.toml
├── README.md
├── docs/
│   ├── vllm-qwen3-deployment-guide.md
│   └── vllm-usage-tutorial.md
├── models/
│   └── Qwen3-1.7B/
├── scripts/
│   ├── setup.sh
│   ├── download_model.sh
│   ├── verify_model.sh
│   ├── check_status.sh
│   ├── check_gpu.sh
│   ├── cuda_env.sh
│   ├── serve.sh
│   └── stop.sh
├── src/
│   └── client_test.py
└── templates/
    └── qwen3_no_think.jinja
```

重要原则：

- 模型提前下载到 `models/Qwen3-1.7B`。
- vLLM 启动时只读取本地模型，不依赖 Hugging Face 在线下载。
- 服务器端口、GPU、模型名都从 `.env` 配置。
- 国内服务器默认走 ModelScope 下载模型，Python 包走国内 PyPI 镜像。

## 3. 服务器前置检查

进入项目目录：

```bash
cd ~/code/qwen3-vllm
```

检查 GPU：

```bash
./scripts/check_gpu.sh
```

重点看：

```text
GPU 编号
显存大小
NVIDIA Driver Version
CUDA Version
```

如果服务器有多张卡，`nvidia-smi` 里显示的编号就是 `.env` 里的 `GPU_ID`。

检查项目状态：

```bash
./scripts/check_status.sh
```

理想状态类似：

```text
uv: uv 0.9.8
python: Python 3.12.x
torch: 2.x.x+cu124
torch CUDA runtime: 12.x
transformers: 4.51.3
vllm import: OK
Model looks complete: models/Qwen3-1.7B
```

## 4. `.env` 核心配置

从示例文件创建配置：

```bash
cp .env.example .env
```

推荐配置：

```bash
# 要使用的 GPU 编号
GPU_ID=0

# 模型配置
MODEL_ID=Qwen/Qwen3-1.7B
MODELSCOPE_MODEL_ID=Qwen/Qwen3-1.7B
MODEL_DIR=./models/Qwen3-1.7B
SERVED_MODEL_NAME=qwen3-1.7b

# 国内服务器默认使用 ModelScope 下载模型
DOWNLOAD_SOURCE=modelscope

# uv 和 Python 包镜像
UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
PYTHON_VERSION=3.12
UV_PYTHON_DOWNLOADS=never
TORCH_BACKEND=cu124
VLLM_VERSION=0.8.5
TRANSFORMERS_VERSION=4.51.3

# vLLM 服务配置
HOST=0.0.0.0
PORT=20000
API_KEY=local-qwen3
DTYPE=auto
MAX_MODEL_LEN=4096
GPU_MEMORY_UTILIZATION=0.70
CPU_OFFLOAD_GB=1
ENFORCE_EAGER=1

ENABLE_REASONING=0

# OpenAI tools 自动工具选择
ENABLE_AUTO_TOOL_CHOICE=1
TOOL_CALL_PARSER=hermes
TOOL_PARSER_PLUGIN=

# 日志配置，nohup 日志默认只保留 warning/error
VLLM_LOGGING_LEVEL=WARNING
UVICORN_LOG_LEVEL=warning
TRANSFORMERS_VERBOSITY=warning
DISABLE_UVICORN_ACCESS_LOG=1
DISABLE_VLLM_REQUEST_LOG=1
DISABLE_VLLM_STATS_LOG=1
STARTUP_SUMMARY=0

# 无科学上网服务器建议关闭
ALLOW_REMOTE_MODEL=0
```

### 4.1 选择 GPU

使用第 1 张卡：

```bash
GPU_ID=0
```

使用第 2 张卡：

```bash
GPU_ID=1
```

`scripts/serve.sh` 会把它转换为：

```bash
CUDA_VISIBLE_DEVICES=${GPU_ID}
```

### 4.2 自定义端口

改 `.env`：

```bash
PORT=20000
```

启动后服务地址是：

```text
http://服务器IP:20000/v1
```

### 4.3 服务模型名

`SERVED_MODEL_NAME` 是客户端请求时使用的模型名：

```bash
SERVED_MODEL_NAME=qwen3-1.7b
```

客户端请求时也要写：

```json
{
  "model": "qwen3-1.7b"
}
```

不要把客户端里的 `model` 写成 Hugging Face 原始名，除非你的服务端也用同名启动。

## 5. 安装环境

运行：

```bash
./scripts/setup.sh
```

如果你之前已经装过错误版本，例如 `vllm 0.24.x`、`torch+cu129`、CUDA 13 组件，建议重建虚拟环境：

```bash
UV_VENV_CLEAR=1 ./scripts/setup.sh
```

当前服务器推荐锁定：

```bash
TORCH_BACKEND=cu124
VLLM_VERSION=0.8.5
TRANSFORMERS_VERSION=4.51.3
```

原因：

- 你这台服务器之前出现过 CUDA runtime 与驱动不兼容。
- `vllm 0.24.x` 会拉取较新的 CUDA 组件，可能需要 CUDA 13 runtime。
- `transformers` 过新时，旧 vLLM 可能报 `Qwen2Tokenizer has no attribute all_special_tokens_extended`。

安装完成后检查：

```bash
./scripts/check_status.sh
```

## 6. 下载模型

国内服务器推荐：

```bash
./scripts/download_model.sh
```

默认配置：

```bash
DOWNLOAD_SOURCE=modelscope
MODELSCOPE_MODEL_ID=Qwen/Qwen3-1.7B
MODEL_DIR=./models/Qwen3-1.7B
```

下载完成后校验：

```bash
./scripts/verify_model.sh
```

`Qwen/Qwen3-1.7B` 至少应包含：

```text
config.json
generation_config.json
tokenizer.json
tokenizer_config.json
model.safetensors.index.json
model-00001-of-00002.safetensors
model-00002-of-00002.safetensors
```

如果校验提示权重缺失或 `.incomplete` 文件存在，重跑：

```bash
./scripts/download_model.sh
```

### 6.1 Hugging Face 镜像备用方案

如果你要走 Hugging Face 镜像：

```bash
DOWNLOAD_SOURCE=huggingface
HF_ENDPOINT=https://hf-mirror.com
HF_HUB_DISABLE_XET=1
HF_HUB_ENABLE_HF_TRANSFER=0
HF_MAX_WORKERS=2
```

如果大文件下载不稳定，把并发降到 1：

```bash
HF_MAX_WORKERS=1
```

国内无科学上网服务器上，更推荐 ModelScope，因为 Hugging Face 大文件可能触发 Xet/CAS 链路。

## 7. 启动 vLLM 服务

前台启动：

```bash
./scripts/serve.sh
```

后台启动：

```bash
mkdir -p logs
nohup ./scripts/serve.sh > logs/vllm.log 2>&1 < /dev/null &
tail -f logs/vllm.log
```

默认 `logs/vllm.log` 只保留 warning/error。项目通过以下配置关闭常见 INFO 日志：

```bash
VLLM_LOGGING_LEVEL=WARNING
UVICORN_LOG_LEVEL=warning
TRANSFORMERS_VERBOSITY=warning
DISABLE_UVICORN_ACCESS_LOG=1
DISABLE_VLLM_REQUEST_LOG=1
DISABLE_VLLM_STATS_LOG=1
STARTUP_SUMMARY=0
```

含义：

- `VLLM_LOGGING_LEVEL=WARNING`：vLLM Python 日志只输出 warning 及以上。
- `UVICORN_LOG_LEVEL=warning`：uvicorn 只输出 warning 及以上。
- `TRANSFORMERS_VERBOSITY=warning`：transformers 只输出 warning 及以上。
- `DISABLE_UVICORN_ACCESS_LOG=1`：关闭 HTTP access log。
- `DISABLE_VLLM_REQUEST_LOG=1`：关闭 vLLM 请求日志。
- `DISABLE_VLLM_STATS_LOG=1`：关闭周期性统计日志。
- `STARTUP_SUMMARY=0`：关闭 `serve.sh` 自己打印的启动摘要。

停止服务：

```bash
./scripts/stop.sh
```

确认服务监听：

```bash
ss -lntp | grep "${PORT:-20000}"
```

健康检查：

```bash
curl http://127.0.0.1:${PORT:-20000}/v1/models \
  -H "Authorization: Bearer ${API_KEY:-local-qwen3}"
```

注意：不要直接运行 `.venv/bin/vllm serve ...`。本项目的 `serve.sh` 会加载 `scripts/cuda_env.sh`，把 pip 安装的 CUDA runtime 路径加入 `LD_LIBRARY_PATH`。否则可能出现：

```text
ImportError: libcudart.so.13: cannot open shared object file
```

## 8. `vllm serve` 常用参数

官方基础形式：

```bash
vllm serve <model_path_or_model_id> \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype auto
```

本项目对应形式大致是：

```bash
vllm serve ./models/Qwen3-1.7B \
  --host 0.0.0.0 \
  --port 20000 \
  --served-model-name qwen3-1.7b \
  --dtype auto \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.70 \
  --api-key local-qwen3
```

常用参数说明：

| 参数 | 作用 | 建议 |
| --- | --- | --- |
| `--host` | 监听地址 | 对外访问用 `0.0.0.0` |
| `--port` | 监听端口 | 从 `.env` 的 `PORT` 控制 |
| `--served-model-name` | API 中使用的模型名 | 建议短名，如 `qwen3-1.7b` |
| `--dtype` | 权重和计算数据类型 | 通常用 `auto` |
| `--max-model-len` | 最大上下文长度 | 显存紧张时降低 |
| `--gpu-memory-utilization` | vLLM 可使用的显存比例 | 0.70 到 0.90 之间调 |
| `--tensor-parallel-size` | 张量并行 GPU 数 | 多卡部署时使用 |
| `--api-key` | OpenAI 兼容接口鉴权 | 内网也建议设置 |
| `--trust-remote-code` | 允许执行模型仓库自定义代码 | 只对可信模型开启 |
| `--enforce-eager` | 禁用 CUDA graph，降低兼容问题 | 老环境可开启 |
| `--cpu-offload-gb` | 将部分权重 offload 到 CPU | 显存紧张时可用 |
| `--enable-auto-tool-choice` | 允许客户端使用 `tool_choice: "auto"` | 使用 OpenAI tools 时开启 |
| `--tool-call-parser` | 解析模型输出中的工具调用 | Qwen/QwQ 通常用 `hermes` |

## 9. 单卡部署

`.env`：

```bash
GPU_ID=0
TENSOR_PARALLEL_SIZE=1
MAX_MODEL_LEN=4096
GPU_MEMORY_UTILIZATION=0.70
```

启动：

```bash
./scripts/serve.sh
```

`Qwen3-1.7B` 单卡通常足够。显存小于 8GB 时，可以尝试：

```bash
MAX_MODEL_LEN=2048
GPU_MEMORY_UTILIZATION=0.60
CPU_OFFLOAD_GB=2
```

## 10. 多卡部署

vLLM 支持张量并行，官方用法类似：

```bash
vllm serve facebook/opt-13b --tensor-parallel-size 4
```

本项目如果要扩展多卡，需要在 `.env` 和 `serve.sh` 中启用 `TENSOR_PARALLEL_SIZE`。一般规则：

- `CUDA_VISIBLE_DEVICES=0,1` 对应两张卡。
- `--tensor-parallel-size 2` 表示模型切到两张卡上。
- 张量并行更适合大模型；`Qwen3-1.7B` 没必要多卡。

示例手动命令：

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve ./models/Qwen3-1.7B \
  --host 0.0.0.0 \
  --port 20000 \
  --served-model-name qwen3-1.7b \
  --tensor-parallel-size 2 \
  --dtype auto
```

## 11. OpenAI 兼容接口推理

vLLM 启动后默认提供 OpenAI 兼容接口：

```text
http://服务器IP:端口/v1
```

### 11.1 查看模型列表

```bash
curl http://127.0.0.1:20000/v1/models \
  -H "Authorization: Bearer local-qwen3"
```

### 11.2 Chat Completions

```bash
curl http://127.0.0.1:20000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer local-qwen3" \
  -d '{
    "model": "qwen3-1.7b",
    "messages": [
      {"role": "system", "content": "你是一个简洁、准确的中文助手。"},
      {"role": "user", "content": "用三句话解释 vLLM 是什么。"}
    ],
    "temperature": 0.7,
    "top_p": 0.8,
    "max_tokens": 512
  }'
```

### 11.3 流式输出

```bash
curl http://127.0.0.1:20000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer local-qwen3" \
  -d '{
    "model": "qwen3-1.7b",
    "messages": [
      {"role": "user", "content": "写一个 Python 快速排序示例。"}
    ],
    "temperature": 0.6,
    "max_tokens": 800,
    "stream": true
  }'
```

### 11.4 Python OpenAI SDK 调用

安装：

```bash
uv pip install openai
```

脚本：

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:20000/v1",
    api_key="local-qwen3",
)

resp = client.chat.completions.create(
    model="qwen3-1.7b",
    messages=[
        {"role": "system", "content": "你是一个中文技术助手。"},
        {"role": "user", "content": "给我一个 vLLM 部署排错清单。"},
    ],
    temperature=0.7,
    top_p=0.8,
    max_tokens=800,
)

print(resp.choices[0].message.content)
```

流式：

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:20000/v1",
    api_key="local-qwen3",
)

stream = client.chat.completions.create(
    model="qwen3-1.7b",
    messages=[{"role": "user", "content": "解释 PagedAttention。"}],
    stream=True,
    max_tokens=800,
)

for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

### 11.5 Completions 接口

部分旧客户端使用 `/v1/completions`：

```bash
curl http://127.0.0.1:20000/v1/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer local-qwen3" \
  -d '{
    "model": "qwen3-1.7b",
    "prompt": "用中文解释张量并行：",
    "temperature": 0.7,
    "max_tokens": 300
  }'
```

对 Qwen3 这类聊天模型，更推荐使用 `/v1/chat/completions`。

### 11.6 Tools / Function Calling

如果客户端请求里包含：

```json
{
  "tools": [],
  "tool_choice": "auto"
}
```

服务端启动时必须开启：

```bash
--enable-auto-tool-choice --tool-call-parser hermes
```

本项目通过 `.env` 控制：

```bash
ENABLE_AUTO_TOOL_CHOICE=1
TOOL_CALL_PARSER=hermes
```

示例请求：

```bash
curl http://127.0.0.1:20000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer local-qwen3" \
  -d '{
    "model": "qwen3-1.7b",
    "messages": [
      {"role": "user", "content": "北京现在天气怎么样？请调用工具。"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "查询城市天气",
          "parameters": {
            "type": "object",
            "properties": {
              "city": {
                "type": "string",
                "description": "城市名"
              }
            },
            "required": ["city"]
          }
        }
      }
    ],
    "tool_choice": "auto",
    "temperature": 0.2,
    "max_tokens": 512
  }'
```

注意：

- `tool_choice: "auto"` 只是让模型决定是否调用工具。
- vLLM 不会真的执行你的函数；它只会返回 `tool_calls`，函数执行要由客户端或业务后端完成。
- Qwen/QwQ 类模型在 vLLM 官方示例中常用 `hermes` parser。
- Qwen3-Coder 新模型可按 vLLM 文档使用 `qwen3_coder`，但不要盲目套到 `Qwen3-1.7B`。

## 12. 推理参数怎么调

常见请求参数：

| 参数 | 作用 | 常用值 |
| --- | --- | --- |
| `temperature` | 随机性，越高越发散 | 0.2 到 0.8 |
| `top_p` | nucleus sampling 截断 | 0.8 到 0.95 |
| `max_tokens` | 最多生成 token 数 | 256 到 4096 |
| `presence_penalty` | 鼓励引入新主题 | 0 到 1 |
| `frequency_penalty` | 降低重复 | 0 到 1 |
| `stop` | 遇到指定字符串停止 | 视业务而定 |
| `stream` | 是否流式返回 | 交互场景用 `true` |

推荐起点：

```json
{
  "temperature": 0.7,
  "top_p": 0.8,
  "max_tokens": 1024
}
```

更稳定、偏事实：

```json
{
  "temperature": 0.2,
  "top_p": 0.8,
  "max_tokens": 1024
}
```

更发散、偏创作：

```json
{
  "temperature": 0.9,
  "top_p": 0.95,
  "max_tokens": 1500
}
```

## 13. Qwen3 思考模式

Qwen3 支持 thinking / non-thinking 两种输出习惯。部署时要区分两个概念：

- 关闭思考模式：让模型不要输出 `<think>...</think>` 这类思考内容。
- reasoning parser：把模型的 reasoning 内容解析到 OpenAI 响应结构中的 `reasoning_content`。

本项目部署层默认：

```bash
ENABLE_REASONING=0
```

含义：

- 不在部署层关闭 Qwen3 思考模式，保留模型原始 chat template 行为。
- 你当前使用的 `vllm 0.8.5` 不支持 `--reasoning-parser qwen3`，只支持少量 parser。
- 如果传 `--reasoning-parser qwen3`，会报：

```text
argument --reasoning-parser: invalid choice: 'qwen3'
```

如果某个客户端确实要关闭思考模式，不要改服务端默认启动参数，优先在客户端层处理：

1. 如果客户端自己调用 tokenizer，可在 `apply_chat_template(..., enable_thinking=False)` 中关闭。
2. 如果客户端走 OpenAI 接口，可在 system prompt 中明确要求不要输出思考过程。
3. 项目内保留 `templates/qwen3_no_think.jinja` 作为备用模板，但 `serve.sh` 不默认使用它。

客户端也可以补一条 system prompt：

```json
{"role": "system", "content": "直接给出最终答案，不要输出思考过程，不要输出 <think> 标签。"}
```

## 14. 离线推理用法

在线服务适合业务系统调用；离线推理适合批量任务、脚本处理、测试模型输出。

示例：

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="./models/Qwen3-1.7B",
    dtype="auto",
    max_model_len=4096,
    trust_remote_code=False,
)

sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.8,
    max_tokens=512,
)

prompts = [
    "用中文解释 vLLM 的连续批处理。",
    "写一个 Python 读取 JSON 文件的例子。",
]

outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    print("Prompt:", output.prompt)
    print("Output:", output.outputs[0].text)
```

如果你要按聊天模板构造 prompt，可以使用 transformers tokenizer：

```python
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

model_dir = "./models/Qwen3-1.7B"

tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
messages = [
    {"role": "system", "content": "你是一个中文技术助手。"},
    {"role": "user", "content": "解释 vLLM 的 KV cache。"},
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)

llm = LLM(model=model_dir, dtype="auto", max_model_len=4096)
params = SamplingParams(temperature=0.7, top_p=0.8, max_tokens=512)
outputs = llm.generate([prompt], params)

print(outputs[0].outputs[0].text)
```

## 15. 常见故障排查

### 15.1 `huggingface-cli` 已废弃

现象：

```text
Warning: `huggingface-cli` is deprecated and no longer works. Use `hf` instead.
```

处理：

- 使用 `hf download`。
- 本项目默认改用 ModelScope，避免 Hugging Face 大文件链路问题。

### 15.2 ModelScope 参数不兼容

现象：

```text
modelscope ... error: unrecognized arguments: --local-dir
```

原因：

服务器上的 ModelScope CLI 是旧版，使用 `--local_dir` 而不是 `--local-dir`。

处理：

```bash
./scripts/download_model.sh
```

脚本会自动检测新旧参数。

### 15.3 模型文件大小不完全等于 metadata

现象：

```text
weight size mismatch
```

说明：

`model.safetensors.index.json` 里的 `metadata.total_size` 是张量数据大小，不包含 safetensors header。磁盘文件大小略大是正常现象。

处理：

```bash
./scripts/verify_model.sh
```

当前校验逻辑是判断真实权重大小不小于 metadata 中的张量大小。

### 15.4 `libcudart.so.13` 缺失

现象：

```text
ImportError: libcudart.so.13: cannot open shared object file
```

处理：

使用项目脚本启动：

```bash
./scripts/serve.sh
```

不要绕过 `scripts/cuda_env.sh`。

### 15.5 CUDA driver 不支持 runtime

现象：

```text
CUDA driver version is insufficient for CUDA runtime version
```

处理：

重建环境并锁定 CUDA 12.4 后端：

```bash
UV_VENV_CLEAR=1 TORCH_BACKEND=cu124 VLLM_VERSION=0.8.5 TRANSFORMERS_VERSION=4.51.3 ./scripts/setup.sh
```

再检查：

```bash
./scripts/check_status.sh
```

确认 `torch CUDA runtime` 不是 13.x。

### 15.6 tokenizer 属性错误

现象：

```text
AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended
```

处理：

锁定 transformers：

```bash
TRANSFORMERS_VERSION=4.51.3
UV_VENV_CLEAR=1 ./scripts/setup.sh
```

### 15.7 `--reasoning-parser qwen3` 不支持

现象：

```text
argument --reasoning-parser: invalid choice: 'qwen3'
```

处理：

`.env` 保持：

```bash
ENABLE_REASONING=0
```

旧版 vLLM 不要传 `--reasoning-parser qwen3`。

### 15.8 `tool_choice=auto` 报 Bad Request

现象：

```text
Bad Request "auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set
```

原因：

客户端传了 OpenAI tools，并且设置了：

```json
{"tool_choice": "auto"}
```

但 vLLM 服务端启动时没有开启自动工具选择。

处理：

`.env` 设置：

```bash
ENABLE_AUTO_TOOL_CHOICE=1
TOOL_CALL_PARSER=hermes
```

然后重启：

```bash
./scripts/stop.sh
./scripts/serve.sh
```

如果你的 vLLM 版本太旧，启动日志会提示不支持 `--enable-auto-tool-choice`。这种情况下要么升级 vLLM，要么客户端不要传：

```json
{"tool_choice": "auto"}
```

也可以改成：

```json
{"tool_choice": "none"}
```

### 15.9 显存不足

现象：

```text
CUDA out of memory
```

处理顺序：

```bash
MAX_MODEL_LEN=2048
GPU_MEMORY_UTILIZATION=0.60
CPU_OFFLOAD_GB=2
ENFORCE_EAGER=1
```

然后重启：

```bash
./scripts/serve.sh
```

### 15.10 端口被占用

查看：

```bash
ss -lntp | grep 20000
```

处理：

```bash
./scripts/stop.sh
```

或者修改 `.env`：

```bash
PORT=20001
```

## 16. 生产使用建议

最小可用部署：

```bash
cd ~/code/qwen3-vllm
./scripts/check_status.sh
nohup ./scripts/serve.sh > logs/vllm.log 2>&1 < /dev/null &
tail -f logs/vllm.log
```

对业务系统暴露时建议：

- 设置 `API_KEY`，不要空密钥。
- 只在内网开放端口，公网前面加 Nginx、鉴权和限流。
- 固定 `SERVED_MODEL_NAME`，客户端不要依赖本地路径。
- 监控 `logs/vllm.log`、GPU 显存、GPU 利用率。
- 升级 vLLM 前先在测试环境验证 CUDA runtime、transformers 和 Qwen3 模板兼容性。

## 17. 最短操作清单

第一次部署：

```bash
cd ~/code/qwen3-vllm
cp .env.example .env
UV_VENV_CLEAR=1 ./scripts/setup.sh
./scripts/download_model.sh
./scripts/check_status.sh
./scripts/serve.sh
```

后台运行：

```bash
mkdir -p logs
nohup ./scripts/serve.sh > logs/vllm.log 2>&1 < /dev/null &
tail -f logs/vllm.log
```

停止：

```bash
./scripts/stop.sh
```

测试推理：

```bash
curl http://127.0.0.1:20000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer local-qwen3" \
  -d '{
    "model": "qwen3-1.7b",
    "messages": [
      {"role": "user", "content": "你好，简单介绍一下你自己。"}
    ],
    "max_tokens": 300,
    "temperature": 0.7
  }'
```
