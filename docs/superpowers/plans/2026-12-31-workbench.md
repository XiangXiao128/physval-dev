# 本机训练工作台实施计划

按[已确认的设计](../specs/2026-12-31-local-workbench-design.md)，复用 Python 3.12、标准库 HTTP 服务、静态 HTML/CSS/JS 和现有两个命令行入口。服务仅监听回环地址，任务和用户数据保存在 Git 忽略目录。采用并行实现，各模块独立测试，最后验证真实 HTTP 入口。

- [x] 在 `scripts/g1_storecups/workbench_data.py` 管理默认数据、目录登记和文件夹上传。测试元数据契约、文件完整传输、路径边界、中断与重复提交。
- [x] 在 `scripts/g1_storecups/workbench_jobs.py` 从 YAML 生成配置并管理独占的后台任务和日志。测试并发提交、服务重启、失败退出和配置隔离。
- [x] 在 `scripts/g1_storecups/workbench_ui/` 实现中文实验、数据集、报告页面及新建任务表单。用真实 API 数据展示历史报告和任务记录，覆盖小屏及错误状态。
- [x] 在 `scripts/g1_storecups/workbench.py` 集成 HTTP 接口、报告发现和资源访问。通过报告清单限制静态文件范围，验证现有报告的相对链接和缺失资源行为。
- [x] 更新 README，运行单元及契约测试，再用短训练和短评测验证。通过浏览器核对页面、报告与曲线，保留可访问的本机服务。
