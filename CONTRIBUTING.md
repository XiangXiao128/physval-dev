# 开发与测试

从仓库根目录使用 Python 3.12。G1 数据适配、训练和评测入口位于 `scripts/g1_storecups/`；仿真场景、策略服务与成功判据位于 `examples/g1_storecups_arena/`。新增 Python、YAML 文件须包含 Apache-2.0 SPDX 标头。

```bash
uv run --frozen pytest tests/unit tests/contract
```

涉及视频解码或模型张量的用例使用 PyAV、PyArrow 或 JAX 等运行时依赖，pytest 会显示因缺少依赖而跳过的用例。更新数据适配或模型代码时，可在已安装这些依赖的 OpenPI 环境中运行对应用例。修改闭环场景或评分时，请用相同仿真参数和种子核对结果。[安装说明](scripts/g1_storecups/README.md) · [闭环手册](scripts/g1_storecups/WORKFLOW.zh-CN.md)
