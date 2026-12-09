# 实践作业协作规则

- 每次新增、修改或移除功能，都必须为该次改动创建 Git 提交。如果改动后的功能与[当前实验方案](./image_enhancement_quality_evaluation_SOP.md)的设计不一致，必须同步更新方案中的对应内容，并将方案更新与功能改动纳入同一提交。
- 只在个人分支（如 `personal/dou`）创建提交，禁止直接向 `master`、`main` 或 `dev` 提交。集成时先在个人分支执行 `git rebase dev`，再将 `dev` 快进到该个人分支。发布时先在 `dev` 执行 `git rebase main`，再将 `main` 快进到 `dev`。两次快进都使用 `git merge --ff-only`，禁止从个人分支直接进入 `main`。
