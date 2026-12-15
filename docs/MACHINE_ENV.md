# Machine Environment — `bob-Precision-5480`

> 本机开发环境文档（Dell Precision 5480）。供协作者快速了解硬件、软件与网络配置。
> 最后更新：2026-09-17

---

## 1. 硬件配置 / Hardware

| 部件 | 规格 |
|---|---|
| 主机 | Dell Precision 5480（hostname: `bob-Precision-5480`）|
| CPU | 13th Gen Intel Core i7-13800H（14 物理核 / 20 逻辑线程，1 Socket）|
| 内存 | 30 GiB（DDR）|
| 磁盘 | 1.8 TB SSD（可用 ~1.7 TB，LVM: `ubuntu--vg-ubuntu--lv`）|
| GPU | NVIDIA RTX 2000 Ada Generation Laptop GPU |
| 显存 | 8188 MiB（8 GB）|
| CUDA 算力 | 8.9（Ada Lovelace，24 SM）|
| 显卡驱动 | 595.91.07 |
| CUDA Runtime | 13.0（通过 pip 安装的 `nvidia-*` 组件，无需系统 CUDA Toolkit）|

### GPU 满载测试结果（2026-09-17，`gpu_stress_test.py`）

- 负载：18944×18944 float32 矩阵乘法 × 6
- 吞吐：**4.90 TFLOPS**
- 利用率：平均/峰值 **100%**
- 温度：平均 62.4°C / 峰值 65.0°C
- 功耗：平均 44.2 W / 峰值 45.1 W（笔记本 GPU 受功耗墙限制，SM 频率 ~1.2–1.3 GHz）

---

## 2. 操作系统 / OS

| 项目 | 值 |
|---|---|
| 发行版 | Ubuntu 26.04.1 LTS (Resolute Raccoon) |
| 内核 | 7.0.0-31-generic |
| 架构 | x86_64 |

---

## 3. 网络环境 / Network ⚠️ 重要

**本机位于中国大陆，无法访问国际互联网**（PyPI 直连极慢/超时），所有 Python 依赖必须走国内镜像。

### pip 镜像配置（已写入用户级与项目 venv 级）

```ini
index-url = https://mirrors.aliyun.com/pypi/simple/          # 主源（实测 ~10 MB/s）
extra-index-url = https://pypi.tuna.tsinghua.edu.cn/simple/  # 备用源（清华，~9 MB/s）
timeout = 30
```

- 配置文件：`~/.config/pip/pip.conf`、`.venv/pip.conf`
- 若阿里云变慢，临时切清华：`pip install <pkg> -i https://pypi.tuna.tsinghua.edu.cn/simple/`
- **本机无公网 IPv6**，请勿依赖 IPv6 连接
- Netdata 官方源（`get.netdata.cloud`）可直连

---



