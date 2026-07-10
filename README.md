# Qwen3 vLLM uv 服务器部署项目

详细教程和问题记录见：

```text
docs/vllm-usage-tutorial.md
docs/vllm-qwen3-deployment-guide.md
```


## 服务器要求

- Linux 服务器
- NVIDIA 驱动和 `nvidia-smi`
- Python 3.12 已在服务器本地安装，或已提前放入 uv 的 Python 缓存
- 已安装 `uv`
- 能访问 Hugging Face 镜像站，默认使用 `https://hf-mirror.com`
- 能访问国内 PyPI 镜像站，默认使用清华源

先看服务器显卡：

```bash
./scripts/check_gpu.sh
```

查看当前项目状态：

```bash
./scripts/check_status.sh
```

## 1. 准备环境

```bash
cd qwen3-vllm
cp .env.example .env
./scripts/setup.sh
```

如果服务器没安装 `uv`，不要在无科学上网环境里直接依赖国外安装脚本。建议任选一种：

- 使用系统包管理器安装 uv
- 在能联网的机器下载 uv 二进制后上传到服务器
- 让服务器管理员提前安装 uv 到 `PATH`

`setup.sh` 会读取 `.env` 中的 Python 和 uv 镜像配置。默认使用清华 PyPI 镜像：

```bash
PYTHON_VERSION=3.12
UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
UV_PYTHON_DOWNLOADS=never
TORCH_BACKEND=cu124
VLLM_VERSION=0.8.5
TRANSFORMERS_VERSION=4.51.3
```

也可以换成其他国内镜像：

```bash
UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/
UV_DEFAULT_INDEX=https://pypi.mirrors.ustc.edu.cn/simple/
UV_DEFAULT_INDEX=https://mirrors.cloud.tencent.com/pypi/simple/
```

如果安装时看起来很慢，通常是在下载 vLLM、PyTorch 和 CUDA wheel。脚本现在会打印当前进行到哪一步。之前容易卡在 `uv venv --seed`，现在已经去掉 `--seed`，创建虚拟环境不会再为了安装 pip 去访问 PyPI。

我这边验证时，`vllm` 安装阶段会下载 `torch`、`triton`、`nvidia-cublas`、`nvidia-cudnn`、`flashinfer` 等大包，单个包可能有几百 MB。服务器网络慢时这一步等几分钟到几十分钟是正常的。

`UV_PYTHON_DOWNLOADS=never` 会阻止 uv 自动从海外源下载 Python。如果服务器没有 Python 3.12，`setup.sh` 会直接报错并列出本地可用 Python，而不是卡住。

如果启动时报：

```text
CUDA driver version is insufficient for CUDA runtime version
```

说明 `.venv` 里的 PyTorch/vLLM CUDA runtime 比服务器 NVIDIA 驱动支持的 CUDA 版本更新。`vllm 0.24.x` 会拉 CUDA 13 组件，不适合这台 CUDA 12.x 服务器。建议使用：

```bash
UV_VENV_CLEAR=1 TORCH_BACKEND=cu124 VLLM_VERSION=0.8.5 ./scripts/setup.sh
```

`UV_VENV_CLEAR=1` 会重建虚拟环境，避免旧的 `torch+cu129/cu130` 和 `vllm 0.24.x` 继续残留。

如果启动时报 `Qwen2Tokenizer has no attribute all_special_tokens_extended`，说明 transformers 版本太新。使用：

```bash
TRANSFORMERS_VERSION=4.51.3
UV_VENV_CLEAR=1 TORCH_BACKEND=cu124 VLLM_VERSION=0.8.5 ./scripts/setup.sh
```

## 2. 配置显卡和端口

编辑 `.env`：

```bash
GPU_ID=0
HOST=0.0.0.0
PORT=8000
API_KEY=local-qwen3
```

`GPU_ID=0` 表示使用 `nvidia-smi` 里编号为 0 的卡。要用第 2 张卡就写：

```bash
GPU_ID=1
```

端口直接改 `.env` 中的 `PORT`。例如改成 `9000`：

```bash
PORT=9000
```

然后重新启动：

```bash
./scripts/stop.sh
./scripts/serve.sh
```

## 3. 用镜像下载模型

```bash
./scripts/download_model.sh
```

国内服务器默认使用 ModelScope 下载：

```bash
DOWNLOAD_SOURCE=modelscope
MODELSCOPE_MODEL_ID=Qwen/Qwen3-1.7B
```

模型会下载到：

```text
Qwen/Qwen3-1.7B -> ./models/Qwen3-1.7B
```

如果你明确要使用 Hugging Face 镜像，把 `.env` 改成：

```bash
DOWNLOAD_SOURCE=huggingface
HF_ENDPOINT=https://hf-mirror.com
```

使用 Hugging Face 镜像时必须禁用 Xet/CAS 下载链路，否则大文件可能绕过镜像访问 `xethub.hf.co`：

```bash
HF_HUB_DISABLE_XET=1
HF_HUB_ENABLE_HF_TRANSFER=0
HF_MAX_WORKERS=2
```

如果镜像站下载大文件不稳定，可以把并发改成 1：

```bash
HF_MAX_WORKERS=1
```

权重文件会用 `curl --continue-at -` 逐个下载，支持断点续传。网络中断后直接重跑：

```bash
./scripts/download_model.sh
```

如果你的服务器使用别的镜像，改 `.env`：

```bash
HF_ENDPOINT=https://你的镜像地址
```

下载完成后脚本会自动校验模型权重。如果你想单独检查：

```bash
./scripts/verify_model.sh
```

`Qwen/Qwen3-1.7B` 至少需要这两个权重文件：

```text
model-00001-of-00002.safetensors
model-00002-of-00002.safetensors
```

## 4. 启动 vLLM 服务

```bash
./scripts/serve.sh
```

`serve.sh` 会在启动前检查本地模型是否完整。默认禁止 vLLM 在启动时回退到远程 Hugging Face 下载，这样无科学上网服务器不会在启动阶段隐式访问外网。

部署层面不关闭 Qwen3 思考模式，`serve.sh` 不会默认传 `--chat-template-kwargs '{"enable_thinking": false}'`，也不会默认使用 `templates/qwen3_no_think.jinja`。如果某个客户端需要关闭思考，请在客户端请求或 prompt 层处理。

项目内保留 `templates/qwen3_no_think.jinja` 只是作为备用模板，不会被默认启用。

不要直接运行 `.venv/bin/vllm serve ...`。脚本会自动把 `.venv` 中 pip 安装的 CUDA runtime 路径加入 `LD_LIBRARY_PATH`，否则可能报：

```text
ImportError: libcudart.so.13: cannot open shared object file
```

如果确实要手动运行 vLLM，先执行：

```bash
source scripts/cuda_env.sh
prepend_ld_library_path
```

服务地址：

```text
http://服务器IP:${PORT}/v1
```

模型名：

```text
qwen3-1.7b
```

当前默认关闭 Qwen3 reasoning parser：

```bash
ENABLE_REASONING=0
```

如果你升级到支持 `qwen3` reasoning parser 的 vLLM，并且客户端需要 `reasoning_content`，再改成：

```bash
ENABLE_REASONING=1
```

如果客户端使用 OpenAI tools 并传 `tool_choice: "auto"`，服务端必须开启自动工具选择：

```bash
ENABLE_AUTO_TOOL_CHOICE=1
TOOL_CALL_PARSER=hermes
```

否则会报：

```text
Bad Request "auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set
```

## 5. 测试接口

另开一个 SSH 终端，在项目目录执行：

```bash
source .venv/bin/activate
python src/client_test.py
```

也可以用 curl：

```bash
curl "http://127.0.0.1:${PORT:-8000}/v1/chat/completions" \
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

## 后台运行

简单后台运行：

```bash
mkdir -p logs
nohup ./scripts/serve.sh > logs/vllm.log 2>&1 < /dev/null &
tail -f logs/vllm.log
```

默认日志只保留 warning/error，`INFO`、uvicorn access log、请求日志和统计日志都会关闭。相关配置在 `.env`：

```bash
VLLM_LOGGING_LEVEL=WARNING
UVICORN_LOG_LEVEL=warning
TRANSFORMERS_VERBOSITY=warning
DISABLE_UVICORN_ACCESS_LOG=1
DISABLE_VLLM_REQUEST_LOG=1
DISABLE_VLLM_STATS_LOG=1
STARTUP_SUMMARY=0
```

停止服务：

```bash
./scripts/stop.sh
```

## systemd 示例

把下面内容保存为 `/etc/systemd/system/qwen3-vllm.service`，注意替换 `User` 和项目路径：

```ini
[Unit]
Description=Qwen3 vLLM Server
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=tingfeng
WorkingDirectory=/home/tingfeng/qwen3-vllm
ExecStart=/home/tingfeng/qwen3-vllm/scripts/serve.sh
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

启用：

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now qwen3-vllm
sudo journalctl -u qwen3-vllm -f
```

## 常见调整

- 显存不足：把 `.env` 中 `MAX_MODEL_LEN` 改小，例如 `8192` 或 `4096`。
- 4GB 显卡建议先用：`MAX_MODEL_LEN=4096`、`GPU_MEMORY_UTILIZATION=0.70`、`CPU_OFFLOAD_GB=1`、`ENFORCE_EAGER=1`。同时尽量关闭占用显存的桌面/Electron/浏览器进程。
- 想让 vLLM 自己下载模型：设置 `ALLOW_REMOTE_MODEL=1` 和 `MODEL_PATH=Qwen/Qwen3-1.7B`，并确保 `HF_ENDPOINT` 可访问。不建议在无科学上网服务器上这么做。
- 只允许本机访问：把 `HOST=0.0.0.0` 改成 `HOST=127.0.0.1`。
- 多卡不是必须：`Qwen3-1.7B` 单卡即可运行；本项目默认按单卡部署。
