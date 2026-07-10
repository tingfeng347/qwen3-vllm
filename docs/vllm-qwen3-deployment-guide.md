# Qwen3-1.7B vLLM 部署问题记录与使用教程

本文记录本项目在无科学上网服务器上部署 `Qwen/Qwen3-1.7B` 遇到的问题、原因和修复方式，并给出当前推荐的 vLLM 部署流程。

## 当前推荐环境

适用于国内服务器、CUDA 12.x 驱动环境、小显存或中等显存 GPU。

`.env` 推荐核心配置：

```bash
GPU_ID=0

MODEL_ID=Qwen/Qwen3-1.7B
MODELSCOPE_MODEL_ID=Qwen/Qwen3-1.7B
MODEL_DIR=./models/Qwen3-1.7B
SERVED_MODEL_NAME=qwen3-1.7b

DOWNLOAD_SOURCE=modelscope

UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
PYTHON_VERSION=3.12
UV_PYTHON_DOWNLOADS=never
TORCH_BACKEND=cu124
VLLM_VERSION=0.8.5
TRANSFORMERS_VERSION=4.51.3

HOST=0.0.0.0
PORT=20000
API_KEY=local-qwen3
MAX_MODEL_LEN=4096
GPU_MEMORY_UTILIZATION=0.70
CPU_OFFLOAD_GB=1
ENFORCE_EAGER=1

ENABLE_REASONING=0
ENABLE_AUTO_TOOL_CHOICE=1
TOOL_CALL_PARSER=hermes
VLLM_LOGGING_LEVEL=WARNING
UVICORN_LOG_LEVEL=warning
TRANSFORMERS_VERBOSITY=warning
DISABLE_UVICORN_ACCESS_LOG=1
DISABLE_VLLM_REQUEST_LOG=1
DISABLE_VLLM_STATS_LOG=1
STARTUP_SUMMARY=0
ALLOW_REMOTE_MODEL=0
```

## 遇到的问题与解决方式

### 1. `uv venv --seed` 卡住或访问 PyPI

现象：

```text
Failed to fetch: https://pypi.org/simple/pip/
Temporary failure in name resolution
```

原因：

`uv venv --seed` 会安装 pip/setuptools/wheel 等 seed 包，可能访问官方 PyPI。无科学上网环境容易失败。

修复：

- 去掉 `--seed`
- 使用国内 PyPI 镜像
- 禁止 uv 自动下载 Python

```bash
UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
UV_PYTHON_DOWNLOADS=never
```

### 2. `huggingface-cli` 已废弃

现象：

```text
Warning: `huggingface-cli` is deprecated and no longer works. Use `hf` instead.
```

原因：

新版 `huggingface_hub` 已经把 CLI 切换为 `hf`。

修复：

脚本改为优先使用：

```bash
hf download ...
```

不过在国内服务器上，后续又遇到 Hugging Face Xet/CAS 问题，因此当前默认不再使用 Hugging Face 下载模型，而是使用 ModelScope。

### 3. Hugging Face Xet/CAS 访问失败

现象：

```text
CAS Client Error: HTTP status client error (401 Unauthorized)
domain: https://cas-server.xethub.hf.co
```

原因：

新版 Hugging Face Hub 对大文件可能走 Xet/CAS 下载链路，请求会绕过 `hf-mirror.com`，访问 `xethub.hf.co`。

修复：

禁用 Xet/CAS：

```bash
HF_HUB_DISABLE_XET=1
HF_HUB_ENABLE_HF_TRANSFER=0
```

但即使禁用，`hf-mirror.com` 对大权重文件的 `HEAD` 元数据兼容仍可能不稳定。因此项目默认改用：

```bash
DOWNLOAD_SOURCE=modelscope
```

### 4. ModelScope CLI 新旧版本参数不一致

新版 ModelScope CLI：

```bash
modelscope download Qwen/Qwen3-1.7B --local-dir ./models/Qwen3-1.7B
```

旧版 ModelScope CLI：

```bash
modelscope download --model Qwen/Qwen3-1.7B --local_dir ./models/Qwen3-1.7B
```

修复：

`scripts/download_model.sh` 会读取：

```bash
modelscope download --help
```

并自动选择新旧 CLI 支持的参数。

### 5. 模型文件下载不完整

现象：

```text
Model is incomplete. Missing required files:
  - model-00001-of-00002.safetensors
  - model-00002-of-00002.safetensors
```

原因：

模型 metadata 和 tokenizer 已下载，但权重文件未下载完成。

修复：

运行：

```bash
./scripts/download_model.sh
./scripts/verify_model.sh
```

校验脚本会检查：

```text
model-00001-of-00002.safetensors
model-00002-of-00002.safetensors
```

注意：`model.safetensors.index.json` 中的 `metadata.total_size` 是张量数据大小，不等于 `.safetensors` 文件磁盘大小。文件大小略大是正常的，因为 safetensors 有 header。

### 6. `ImportError: libcudart.so.13`

现象：

```text
ImportError: libcudart.so.13: cannot open shared object file
```

原因：

vLLM/Torch wheel 自带的 CUDA runtime 库在 `.venv` 中，但没有加入 `LD_LIBRARY_PATH`。

修复：

不要直接运行：

```bash
.venv/bin/vllm serve ...
```

应运行：

```bash
./scripts/serve.sh
```

脚本会自动加载：

```bash
source scripts/cuda_env.sh
prepend_ld_library_path
```

如果必须手动运行 vLLM，先执行：

```bash
source scripts/cuda_env.sh
prepend_ld_library_path
```

### 7. CUDA runtime 与服务器驱动不兼容

现象：

```text
CUDA driver version is insufficient for CUDA runtime version
```

原因：

安装了 `vllm 0.24.0`，它会拉 CUDA 13 组件；服务器是 CUDA 12.x 驱动环境，无法运行 CUDA 13 runtime。

修复：

重建虚拟环境，固定 CUDA 12.4 后端和较旧 vLLM：

```bash
UV_VENV_CLEAR=1 TORCH_BACKEND=cu124 VLLM_VERSION=0.8.5 ./scripts/setup.sh
```

检查：

```bash
./scripts/check_status.sh
```

确认不要出现：

```text
torch CUDA runtime: 13.x
```

### 8. `Qwen2Tokenizer has no attribute all_special_tokens_extended`

现象：

```text
AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended
```

原因：

`vllm 0.8.5` 与过新的 `transformers 5.x` 不兼容。

修复：

固定 transformers 到 Qwen3 配置对应的 4.x 版本线：

```bash
TRANSFORMERS_VERSION=4.51.3
UV_VENV_CLEAR=1 TORCH_BACKEND=cu124 VLLM_VERSION=0.8.5 TRANSFORMERS_VERSION=4.51.3 ./scripts/setup.sh
```

检查：

```bash
./scripts/check_status.sh
```

应看到：

```text
transformers: 4.51.3
tokenizer all_special_tokens_extended: True
```

### 9. `--reasoning-parser qwen3` 不支持

现象：

```text
argument --reasoning-parser: invalid choice: 'qwen3' (choose from deepseek_r1, granite)
```

原因：

旧版 vLLM 有 `--reasoning-parser` 参数，但不支持 `qwen3` 选项。

修复：

关闭 reasoning parser：

```bash
ENABLE_REASONING=0
```

注意：这只是不解析 `reasoning_content`，不是关闭 Qwen3 思考模式。

### 10. Qwen3 思考模式不要在部署层默认关闭

当前项目恢复为原始部署行为：`serve.sh` 不默认关闭 Qwen3 思考模式。

也就是说，启动 vLLM 时不会默认传：

```bash
--chat-template-kwargs '{"enable_thinking": false}'
```

也不会默认使用：

```bash
templates/qwen3_no_think.jinja
```

如果某个客户端确实需要关闭思考模式，建议在客户端层处理，例如：

```json
{"role": "system", "content": "直接给出最终答案，不要输出思考过程，不要输出 <think> 标签。"}
```

如果客户端自己调用 tokenizer，可以在客户端代码里使用：

```python
tokenizer.apply_chat_template(..., enable_thinking=False)
```

项目内保留 `templates/qwen3_no_think.jinja` 只是备用模板，不会被默认启用。

### 11. `tool_choice=auto` 报 Bad Request

现象：

```text
Bad Request "auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set
```

原因：

客户端请求 OpenAI Chat Completions 时传了：

```json
{
  "tools": [],
  "tool_choice": "auto"
}
```

但 vLLM 服务端启动时没有开启自动工具选择。vLLM 官方文档要求同时设置：

```bash
--enable-auto-tool-choice --tool-call-parser <parser>
```

修复：

本项目在 `.env` 中配置：

```bash
ENABLE_AUTO_TOOL_CHOICE=1
TOOL_CALL_PARSER=hermes
```

然后重启服务：

```bash
./scripts/stop.sh
./scripts/serve.sh
```

说明：

- `tool_choice: "auto"` 表示让模型自己决定是否调用工具。
- vLLM 只返回 `tool_calls`，不会替你执行函数；真实工具执行要由客户端或业务服务完成。
- Qwen/QwQ 类模型可优先使用 `hermes` parser。
- Qwen3-Coder 新模型可按 vLLM 文档改用 `qwen3_coder`。
- 如果当前 vLLM 版本不支持 `--enable-auto-tool-choice`，只能升级 vLLM，或让客户端不要传 `tool_choice: "auto"`。

临时绕过：

如果业务暂时不需要工具调用，可以让客户端改成：

```json
{
  "tool_choice": "none"
}
```

或直接不要传 `tools` / `tool_choice`。

### 12. 显存不足

现象：

```text
Free memory on device cuda:0 ... is less than desired GPU memory utilization
```

原因：

GPU 空闲显存不足，或 `MAX_MODEL_LEN`、`GPU_MEMORY_UTILIZATION` 过高。

小显存建议：

```bash
MAX_MODEL_LEN=4096
GPU_MEMORY_UTILIZATION=0.70
CPU_OFFLOAD_GB=1
ENFORCE_EAGER=1
```

同时用：

```bash
nvidia-smi
```

关闭占用显存的桌面、浏览器、Electron、旧 vLLM 进程。

## 从零部署流程

### 1. 准备项目

```bash
cd ~/code/qwen3-vllm
cp .env.example .env
```

修改 `.env`：

```bash
GPU_ID=0
PORT=20000
```

### 2. 安装环境

推荐先清空旧虚拟环境：

```bash
UV_VENV_CLEAR=1 ./scripts/setup.sh
```

如果服务器 CUDA 环境是 12.4，显式指定：

```bash
UV_VENV_CLEAR=1 TORCH_BACKEND=cu124 VLLM_VERSION=0.8.5 TRANSFORMERS_VERSION=4.51.3 ./scripts/setup.sh
```

### 3. 下载模型

国内服务器默认使用 ModelScope：

```bash
./scripts/download_model.sh
```

下载完成后校验：

```bash
./scripts/verify_model.sh
```

### 4. 检查状态

```bash
./scripts/check_status.sh
```

重点检查：

```text
vllm import: OK
Model looks complete
tokenizer all_special_tokens_extended: True
```

### 5. 启动服务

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

默认 `logs/vllm.log` 只保留 warning/error，不打印 INFO、请求日志、访问日志和统计日志：

```bash
VLLM_LOGGING_LEVEL=WARNING
UVICORN_LOG_LEVEL=warning
TRANSFORMERS_VERBOSITY=warning
DISABLE_UVICORN_ACCESS_LOG=1
DISABLE_VLLM_REQUEST_LOG=1
DISABLE_VLLM_STATS_LOG=1
STARTUP_SUMMARY=0
```

停止：

```bash
./scripts/stop.sh
```

## vLLM OpenAI 兼容接口使用

服务启动后，默认地址：

```text
http://服务器IP:20000/v1
```

默认模型名：

```text
qwen3-1.7b
```

默认 API Key：

```text
local-qwen3
```

### curl 测试

```bash
curl "http://127.0.0.1:20000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer local-qwen3" \
  -d '{
    "model": "qwen3-1.7b",
    "messages": [
      {"role": "user", "content": "你好，简单介绍一下你自己"}
    ],
    "temperature": 0.6,
    "max_tokens": 256
  }'
```

### Python OpenAI SDK 测试

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:20000/v1",
    api_key="local-qwen3",
)

response = client.chat.completions.create(
    model="qwen3-1.7b",
    messages=[
        {"role": "user", "content": "用三句话介绍 vLLM"}
    ],
    temperature=0.6,
    max_tokens=256,
)

print(response.choices[0].message.content)
```

项目内置测试：

```bash
python src/client_test.py
```

## 常用 vLLM 参数说明

本项目主要使用这些参数：

```bash
vllm serve ./models/Qwen3-1.7B \
  --served-model-name qwen3-1.7b \
  --host 0.0.0.0 \
  --port 20000 \
  --api-key local-qwen3 \
  --dtype auto \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.70 \
  --trust-remote-code
```

参数说明：

- `--served-model-name`：OpenAI API 中使用的模型名。
- `--host`：监听地址，服务器对外访问通常用 `0.0.0.0`。
- `--port`：服务端口。
- `--api-key`：OpenAI 兼容接口鉴权 key。
- `--dtype`：权重 dtype，通常保留 `auto`。
- `--max-model-len`：最大上下文长度，小显存建议降低。
- `--gpu-memory-utilization`：vLLM 可使用的显存比例。
- `--cpu-offload-gb`：部分权重/缓存 offload 到 CPU，旧版 vLLM 不一定支持。
- `--enforce-eager`：关闭 CUDA graph，降低部分显存和兼容性风险。
- `--chat-template`：指定自定义 chat template，本项目用于关闭 Qwen3 thinking。

## 排错命令

查看 GPU：

```bash
nvidia-smi
```

查看项目状态：

```bash
./scripts/check_status.sh
```

查看 vLLM 参数：

```bash
.venv/bin/vllm serve --help
```

查看日志：

```bash
tail -f logs/vllm.log
```

确认 CUDA runtime：

```bash
.venv/bin/python - <<'PY'
import torch
print(torch.__version__)
print(torch.version.cuda)
PY
```

确认 tokenizer：

```bash
.venv/bin/python - <<'PY'
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained("models/Qwen3-1.7B", trust_remote_code=True)
print(type(t))
print(hasattr(t, "all_special_tokens_extended"))
PY
```

## 参考资料

- vLLM 官方文档：https://docs.vllm.ai/
- vLLM OpenAI 兼容服务文档：https://docs.vllm.ai/en/stable/serving/openai_compatible_server.html
- vLLM 安装文档：https://docs.vllm.ai/en/stable/getting_started/installation.html
- Hugging Face Qwen3 模型页面：https://huggingface.co/Qwen/Qwen3-1.7B
- ModelScope：https://modelscope.cn/
