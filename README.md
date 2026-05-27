# Cadrille — 多模态 CAD 生成系统（前后端完整版）

基于 [col14m/cadrille](https://github.com/col14m/cadrille)（ICLR 2026）的预训练权重，提供一个**无 Docker** 的本地 Web 应用：

- **三种输入模态**：自然语言文本 / 单张图片 / 上传 STL·STEP·OBJ·PLY 网格（自动转点云）
- **流式生成**：WebSocket 实时返回模型生成的 CadQuery 代码
- **沙箱执行**：子进程隔离运行 CadQuery 代码，超时保护
- **3D 在线预览**：three.js 渲染 STL，支持 STL/STEP 下载
- **可编辑代码后重跑**：Monaco 编辑器修改生成的代码后一键重新生成模型

---

## 目录结构

```
cadrille-app/
├── backend/                  # FastAPI 后端
│   ├── requirements.txt
│   ├── settings.py
│   ├── cadrille_model.py     # Cadrille 模型类（拷自源仓库，零修改）
│   ├── preprocess.py         # FPS 采样 + 4 视图渲染（去 pytorch3d/open3d 依赖）
│   ├── model_runner.py       # 单例模型 + 流式生成
│   ├── executor.py           # CadQuery 子进程沙箱
│   └── main.py               # FastAPI 路由（REST + WebSocket）
├── frontend/                 # Vite + React + TypeScript 前端
│   ├── package.json
│   ├── vite.config.ts
│   ├── tsconfig.json
│   ├── index.html
│   └── src/
│       ├── main.tsx
│       ├── App.tsx
│       ├── api.ts
│       ├── styles.css
│       └── components/
│           ├── ModeSwitch.tsx
│           ├── FileInput.tsx
│           └── STLViewer.tsx
├── start_backend.sh          # Linux/macOS 启动脚本
├── start_frontend.sh
├── start_backend.bat         # Windows 启动脚本
└── start_frontend.bat
```

---

## 环境要求

| 资源 | 最低 | 推荐 |
|---|---|---|
| GPU 显存 | 6 GB（bfloat16 + SDPA） | 12 GB+（流畅） |
| 系统内存 | 16 GB | 32 GB |
| 操作系统 | Ubuntu 22.04 / Debian 12 / macOS / Windows 10+ WSL2 | Ubuntu 22.04 |
| Python | 3.10–3.12 | 3.11 |
| Node.js | 18+ | 20 LTS |
| CUDA | 11.8 或 12.x | 12.1+ |

> 纯 CPU 推理理论可行但极慢（单次几分钟），不实用。Apple Silicon 上 `mps` 后端可用但需手动改 `device_map`。

---

## 快速开始（Ubuntu/Debian 为例）

### 1. 系统依赖

```bash
sudo apt-get update
sudo apt-get install -y \
    git git-lfs build-essential \
    libgl1 libglib2.0-0 \
    python3.11 python3.11-venv python3.11-dev
```

> macOS：装 `brew install python@3.11 node`，跳过 apt 那一步。
> Windows：推荐 WSL2 + Ubuntu 22.04，原生 Windows 也行但需自行装 Microsoft C++ Build Tools。

### 2. 创建 Python 虚拟环境

```bash
cd cadrille-app
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip wheel
```

### 3. 安装 PyTorch（按你的 CUDA 版本选）

```bash
# CUDA 12.1
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# CUDA 12.4
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

# CUDA 11.8
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118

# 仅 CPU（不推荐）
pip install torch==2.5.1 torchvision==0.20.1
```

### 4. 安装其他后端依赖

```bash
pip install -r backend/requirements.txt
```

**可选加速：装 flash-attention**（10–20% 推理加速）：

```bash
pip install flash-attn==2.7.2.post1 --no-build-isolation
```

装不上不影响功能 —— 代码会自动回落到 PyTorch 内置的 SDPA。

### 5. 下载模型权重（约 5 GB）

```bash
# 推荐 RL 版（生成成功率更高）
pip install -U "huggingface_hub[cli]"
huggingface-cli download maksimko123/cadrille-rl

# 国内访问慢时
# export HF_ENDPOINT=https://hf-mirror.com
# huggingface-cli download maksimko123/cadrille-rl
```

> 不用显式指定路径 —— 模型会缓存到 `~/.cache/huggingface/`，启动时自动找到。
> 如果想用 SFT 版（更小、稍弱），把环境变量 `CADRILLE_CKPT` 设为 `maksimko123/cadrille`。

Qwen2-VL-2B 的 processor 文件（约 100 MB）会在首次启动时自动下载，无需手动操作。

### 6. 启动后端

```bash
./start_backend.sh
# 或直接：
# cd backend && uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
```

首次启动会下载/加载权重，耗时 30 秒–2 分钟。看到 `Model ready in X.Xs` 就好了。

访问 `http://localhost:8000/api/health` 应返回 JSON。

### 7. 安装并启动前端

新开一个终端：

```bash
cd cadrille-app/frontend
npm install     # 首次约 30 秒
npm run dev
# 或：./start_frontend.sh
```

浏览器打开 **http://localhost:5173** 即可使用。

---

## 使用说明

### Text 模式
- 输入一段自然语言描述，例如：
  > A cylindrical washer with outer radius 20mm, inner radius 8mm, thickness 3mm.
- 点 **Generate CAD**。
- 代码流式追加到右上窗格；生成结束后自动调用 CadQuery 执行，右下窗格显示 3D 模型。

### Point Cloud 模式
- 上传 `.stl` / `.obj` / `.step` / `.stp` / `.ply` 文件。
- 后端自动采 256 个 FPS 点喂给模型 —— **效果最好**，强烈建议演示时优先用这个模式。

### Image 模式
- 上传**网格文件**：后端渲染 4 视图拼图（128×128 × 4）。
- 上传**照片**（PNG/JPG）：直接 resize 到 256×256，但效果远不如渲染图（模型没见过真实照片分布）。

### 参数
- **Max new tokens**：生成代码的 token 上限。简单模型 256-512 就够，复杂的可以到 1024。默认 768。
- **Temperature**：0 = 贪心（最稳定），>0 = 采样。生成失败时把它升到 0.3-0.7 重试通常能成功。

### 出错后调整
- 模型输出的 CadQuery 代码不一定能跑通（论文报告 invalidity ratio 10-20%）。
- 出错时下方会显示完整 traceback；可以在 Monaco 编辑器里**直接修改代码**，然后点 **Re-run CadQuery on edited code** 重新执行。
- 或者直接重新 Generate，调高 temperature 多采样几次。

---

## 配置项

通过环境变量调整：

| 变量 | 默认 | 说明 |
|---|---|---|
| `CADRILLE_CKPT` | `maksimko123/cadrille-rl` | 权重路径 或 HF 仓库 id |
| `CADRILLE_PROCESSOR` | `Qwen/Qwen2-VL-2B-Instruct` | Qwen2-VL processor 路径 |
| `CADRILLE_OUTPUT_DIR` | `backend/outputs` | 生成的 STL/STEP 保存位置 |
| `CADRILLE_CADQUERY_TIMEOUT` | `30` | 子进程执行超时（秒） |
| `PORT` | `8000` | 后端端口 |
| `HF_ENDPOINT` | — | HuggingFace 镜像，例如 `https://hf-mirror.com` |

例：

```bash
export CADRILLE_CKPT=/data/models/cadrille-rl
export CADRILLE_OUTPUT_DIR=/var/cadrille/outputs
./start_backend.sh
```

---

## 生产部署提示

- **多用户并发**：当前是 `asyncio.Lock` 串行排队。单 GPU 这是最优解（避免 KV cache 冲突）。
- **多卡**：起多个后端进程绑不同 `CUDA_VISIBLE_DEVICES`，前面挂 nginx 轮询。
- **CORS**：`main.py` 里 `allow_origins=["*"]` 仅供开发；生产改成具体域名。
- **前端打包**：`cd frontend && npm run build`，生成 `dist/` 静态资源，nginx 反代到 `/api` 和 `/ws`。
- **反代示例**（nginx）：
  ```nginx
  location /api/ {
      proxy_pass http://127.0.0.1:8000;
  }
  location /ws/ {
      proxy_pass http://127.0.0.1:8000;
      proxy_http_version 1.1;
      proxy_set_header Upgrade $http_upgrade;
      proxy_set_header Connection "upgrade";
      proxy_read_timeout 600s;
  }
  ```

---

## 常见问题

### 1. `cadquery-ocp` 装不上
- 它是 OCCT 的 Python 绑定，需要预编译 wheel。确认 Python 是 3.10/3.11/3.12（其他版本可能没 wheel）。
- macOS arm64：`pip install cadquery-ocp` 应该有 wheel；如果失败，尝试 `conda install -c cadquery cadquery-ocp`。

### 2. 首次推理特别慢（30 秒+）
正常 —— CUDA kernel 编译 + 权重换页。第二次起会到 5-15 秒。

### 3. 显存爆了
- 关掉 `flash-attn`（自动会回落，但你可以 `pip uninstall flash-attn` 强制）。
- 降低 `max_new_tokens` 到 512。
- 用 SFT 版（略小）：`export CADRILLE_CKPT=maksimko123/cadrille`。

### 4. 生成的代码全是 traceback
- 把 temperature 调到 0.3–0.7 多试几次。
- 文本模式时表述更具体，给出明确数值。
- Image 模式尽量用 mesh 渲染而非真实照片。
- 论文里 invalidity ratio 10-20% 是已知问题，模型不完美。

### 5. WebSocket 连不上
- 检查后端是否在 8000 端口监听。
- 浏览器开发者工具 → Network → WS 看看握手响应。
- nginx 反代漏了 `Upgrade` 头是最常见原因。

### 6. STL 渲染白屏
- 浏览器要支持 WebGL2，Chrome / Firefox / Edge 现代版都行。
- F12 控制台看有没有 STLLoader 报错。

### 7. 我想用自己 fine-tune 的权重
直接 `export CADRILLE_CKPT=/path/to/my_checkpoint` 即可。需要里头有 `Cadrille` 完整的 state dict（继承 Qwen2VL + FourierPointEncoder）。

---

## API 参考

### `POST /api/infer/text`
非流式文本推理。
```json
// request
{ "prompt": "...", "max_new_tokens": 768, "temperature": 0.0 }
// response
{ "code": "import cadquery as cq\nr = cq.Workplane(...)..." }
```

### `WS /ws/infer`
流式推理。
- 客户端第 1 帧（text）：JSON 配置：`{ "mode": "text"|"pc"|"img", "payload": {...} }`
- 客户端第 2 帧（pc/img）：二进制文件内容。
- 服务器推送多帧 JSON：
  - `{ "type": "token", "data": "..." }`
  - `{ "type": "done", "code": "..." }`（结束）
  - `{ "type": "error", "message": "..." }`

### `POST /api/cadquery/execute`
```json
// request
{ "code": "...", "timeout": 30 }
// response
{ "ok": true, "job_id": "ab12cd34..." }
// or
{ "ok": false, "error": "...", "traceback": "..." }
```

### `GET /api/files/{job_id}/{stl|step}`
下载生成的 STL 或 STEP 文件。

---

## 许可

代码遵循上游 cadrille 的 Apache 2.0 协议。模型权重的使用请参考 HuggingFace 上的模型卡。
