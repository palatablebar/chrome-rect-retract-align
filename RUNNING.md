# 本地运行

当前项目为 Python 3.11 纯标准库工程（零第三方依赖），当前执行环境不提供 Docker，无需创建 `.venv`，也不要运行 `pip` / `uv install` 或 `docker compose`。

直接运行测试（0 秒启动）：

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若当前环境已预装 `pytest`，也可直接运行：

```sh
PYTHONPATH=src python3 -m pytest -q
```

请优先使用仓库自带的 CLI 子命令（如 `demo`/`run`、`bench`、`fuzz`/`fault-replay`）进行终端探测、压测与对抗验证；启动服务时直接沿用 README 里的本地命令，去掉 `docker compose exec -T app`。

坏批撤回与留存裁定的本地验证入口（文件库可跨进程/重启）：

```sh
# 撤回槽位级提交键（重复调用为幂等重试，只生效一次；未知键退出码 1）
PYTHONPATH=src python3 -m chrome_rect_align.cli retract --db /tmp/chrome_rect_align.db \
  --commit-key <batch-key>:TANK-CR01
# 查看/重跑留存粒度裁定凭据（COMPACT_EVIDENCE，含耗时与峰值内存实测、红线与哈希）
PYTHONPATH=src python3 -m chrome_rect_align.cli retention --db /tmp/chrome_rect_align.db --adjudicate
```
