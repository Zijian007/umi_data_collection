# UMI 工作台（`./umi-app.sh`）

本地 Web 工作台，把日常四步 `umi-organize → umi-solve → umi-view → umi-export` 收进一个页面：

| 页面 | 能做什么 |
|---|---|
| **任务总览** | 每个任务一行：原片未归档数、take 成功/失败/待求解/已排除、需关注数、数据集是否落后，以及「下一步」按钮；可多选批量求解/导出 |
| **任务详情** | 按批次列出每条 take 的状态与质量（定位缺口、海报误差、夹爪测距、夹爪幅度、可疑原因、失败原因），可查看 `run.log`、单条/单批次/仅失败重新求解、一键排除或恢复、跳转 3D；显示数据集差异（新增/需移除）与可复制的 OpenPI `data` 配置 |
| **归档原片** | 选择 `raw/<任务>` → 已有任务自动继承手别与指令（新任务填写）→ 扫描预览分批计划与异常（格式不符、非当前套件相机及推荐套件、双手落单、手别冲突）→ 确认后入队，可勾选「再求解」「再导出」串联 |
| **作业队列** | 求解车道（严格串行）与归档/导出车道（独立串行）；实时日志（SSE）、进度、取消（SIGINT→SIGTERM→SIGKILL 整个进程组）、失败重试（连同被级联取消的后续步骤） |
| **3D 抽检** | 内嵌原版 UMI Trace（3D 轨迹 + 同步视频 + 标记废片），与任务页排除状态互通 |
| **配置** | 只读展示数据目录、`organize.yaml` 默认值、手别→套件映射与 `config/operations/*.yaml` 生效值及来源 |

## 启动

```bash
./umi-app.sh                      # 默认 http://127.0.0.1:9090
./umi-app.sh --host 0.0.0.0       # 局域网直连（无鉴权，仅在可信网络使用）
ssh -L 9090:127.0.0.1:9090 lab1   # 推荐：在自己电脑上做端口转发后访问 http://127.0.0.1:9090
./umi-app.sh --show-config        # 查看生效配置
```

- 默认值：[`config/operations/app.yaml`](../../config/operations/app.yaml)（`host`、`port`）；数据根目录继承 `storage.yaml` 的 `data_root`（或 `UMI_DATA_ROOT`）。
- 作业数据库与日志：优先 `--cache-dir`，其次环境变量 `UMI_APP_CACHE`，默认 `~/.cache/umi-app/{jobs.db,logs/<作业号>.log}`，不写入数据盘。
- `Ctrl+C` 停止服务时会同步终止运行中作业的整个进程组（含 SLAM / ffmpeg 子进程）；服务被强杀后重启，会按记录的进程启动时刻精确清理残留进程组，并把残留的“运行中”作业标记为失败，可一键重试。只保留最近 300 条已结束作业及其日志。
- 只接受以 IP、`localhost` 或本机主机名访问（防 DNS 重绑定）；通过其他域名别名访问会返回 403。

## 设计约定

- **目录是唯一事实来源**：任务状态全部现读 `raw/`、`tasks/<任务>/<批次>/collection.yaml`、`.pipeline/summary.json`、`excluded_takes.json`、`datasets/<任务>/meta/umi_export.json`；SQLite 只记录作业队列。网页与命令行可以随时交替使用。
- **执行即命令**：每个作业都是对 `./umi-organize.sh <任务> -y`、`./umi-solve.sh …`、`./umi-export.sh …` 的托管调用，页面始终显示等价命令；归档预览复用 `insv_organizer` 的同一套扫描与分批逻辑，但只读、不写归档目录。
- **数据集差异**：比较当前可导出 take（已发布、非局部、未排除）的发布清单路径与 `umi_export.json` 记录，重新求解或排除/恢复后立即显示「需更新 +N −M」。
- **原片未归档数**按文件名估算（格式不符被跳过的原片也会计入），以归档预览结果为准。
- 归档要求 `organize.yaml` 的 `run.mode: auto`（`web` 模式的手工配对仍用 `./umi-organize.sh`）。

## 开发

```bash
./test.sh --unit test_scanner test_jobs test_organizer_bridge test_server
```

后端为纯标准库（`ThreadingHTTPServer` + `sqlite3`），前端为原生 ESM（`src/umi_app/static/`），无需安装或构建。
