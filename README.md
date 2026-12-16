# SAM2 视频传播推理服务 (sam2-service)

基于 FastAPI 与 [Meta SAM 2](https://github.com/facebookresearch/sam2)（`SAM2VideoPredictor`）的视频目标分割 Mask 传播服务。接收帧序列与首帧精标 Mask，自动将目标分割结果传播至后续帧，并返回透明底彩色 PNG Base64 Mask。

支持 **真实推理模式**（CUDA / MPS / CPU）与 **Mock 联调模式**（无需 GPU 和模型权重，直接将首帧 Mask 传播到后续帧）。

## 目录结构

```text
sam2-service/
├── app/
│   ├── main.py          # FastAPI 应用入口与生命周期管理
│   ├── config.py        # 环境变量配置
│   ├── runtime.py       # 进程级 Runner 单例（懒加载 / 预加载）
│   ├── model_runner.py  # 真实 SAM2VideoPredictor 与 Mock 实现
│   ├── mask_io.py       # Mask Base64 编解码与帧图像下载
│   ├── schemas.py       # Pydantic 请求与响应模型
│   └── routes/
│       ├── health.py    # GET /health 健康检查
│       └── propagate.py # POST /propagate 视频 Mask 传播
├── tests/
│   └── test_api.py      # Mock 模式接口冒烟测试
├── weights/             # SAM2 模型权重与配置目录（.pt 权重与对应 .yaml 配置）
└── requirements.txt     # Python 基础依赖
```

## 环境准备

统一使用 Python 3.11 虚拟环境（`.venv311`）：

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
pip install -r requirements.txt
```

### 模型权重准备

将对应的 `.pt` 权重和 `.yaml` 配置一起放入 `weights/` 目录（或通过 `SAM2_CHECKPOINT` / `SAM2_MODEL_CFG` 指定路径），并确保两者型号匹配（例如 `weights/sam2.1_hiera_tiny.pt` 对应 `weights/sam2.1_hiera_t.yaml`）。

## 启动服务

### 1. Mock 模式（本地无 GPU 联调）

```bash
SAM2_MOCK=1 uvicorn app.main:app --host 0.0.0.0 --port 8001
```

### 2. 真实推理模式

```bash
SAM2_CHECKPOINT=./weights/sam2.1_hiera_tiny.pt \
SAM2_MODEL_CFG=./weights/sam2.1_hiera_t.yaml \
SAM2_DEVICE=auto \
uvicorn app.main:app --host 0.0.0.0 --port 8001
```

启动后可访问 Swagger 文档：`http://localhost:8001/docs`

## Docker 部署（推荐）

仓库已包含 `Dockerfile` 与 `docker-compose.yml`（基于 `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`，内置 PyTorch 与 `sam2`，权重通过 `./weights` 目录挂载）。

### 服务器一条命令启动

确保服务器已安装 Docker（GPU 服务器需安装 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)）且已拉取权重文件（`git lfs pull`）：

```bash
docker compose up -d --build
```

- 查看日志：`docker compose logs -f`
- 停止服务：`docker compose down`
- **无 GPU 服务器**：注释掉 `docker-compose.yml` 末尾的 `deploy` 配置块后执行上述命令即可（自动回退到 CPU，或将 `SAM2_MOCK` 设为 `true`）。

## 环境变量配置

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `SAM2_MOCK` | `false` | 是否启用 Mock 模式（`1`/`true`/`yes`/`on` 开启） |
| `SAM2_CHECKPOINT` | `weights/sam2.1_hiera_base_plus.pt` | SAM2 模型权重文件路径 |
| `SAM2_MODEL_CFG` | `weights/sam2.1_hiera_b+.yaml` | SAM2 模型配置路径（支持本地 `.yaml` 文件路径，也兼容 `sam2` 包内置路径） |
| `SAM2_DEVICE` | `cuda` | 推理设备，支持 `cuda`、`mps`、`cpu`、`auto`（不可用时自动回退至 `cpu`） |
| `SAM2_EAGER_LOAD` | `false` | 启动时是否预加载模型（默认首次请求时懒加载） |
| `SAM2_DOWNLOAD_TIMEOUT` | `60` | 下载远程帧图像的超时时间（秒） |
| `SAM2_MAX_FRAMES` | `200` | 单次 `/propagate` 请求允许的最大帧数 |
| `SAM2_CORS_ORIGINS` | `*` | CORS 允许的源，多个源用英文逗号分隔 |

## API 接口

### `GET /health`

健康检查，返回服务状态与当前模型加载信息。

**响应示例：**

```json
{
  "status": "ok",
  "modelLoaded": false,
  "device": "cuda",
  "mock": false
}
```

### `POST /propagate`

基于首帧（`frames[0]`）的精标 Mask，向后续帧（`frames[1:]`）传播分割结果。

- `frames`：至少 2 帧，支持 `http://`、`https://` URL 或本地文件路径。
- `prompts`：至少 1 个实例 Mask，`mask_base64` 支持 `data:image/png;base64,...` 或纯 Base64，兼容透明底彩色 Mask 与黑底白前景 Mask。

**请求示例：**

```json
{
  "frames": [
    { "file_id": "f0", "image_url": "http://example.com/0.jpg" },
    { "file_id": "f1", "image_url": "http://example.com/1.jpg" },
    { "file_id": "f2", "image_url": "http://example.com/2.jpg" }
  ],
  "prompts": [
    {
      "obj_id": 1,
      "annotation_id": "anno_1",
      "category_en": "flat.stair_step",
      "color": "255,0,0",
      "mask_base64": "data:image/png;base64,..."
    }
  ]
}
```

**响应示例：**

```json
{
  "frames": [
    {
      "file_id": "f1",
      "frame_index": 1,
      "masks": [
        {
          "obj_id": 1,
          "annotation_id": "anno_1",
          "category_en": "flat.stair_step",
          "mask_base64": "data:image/png;base64,..."
        }
      ]
    }
  ],
  "device": "cpu",
  "mock": true,
  "elapsed_ms": 12
}
```

## 运行测试

```bash
pytest
```
