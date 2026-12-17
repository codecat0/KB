---

_(适用场景：远程 GPU 服务器开发 / 医学影像与 CV / NLP 与大模型微调 / 自动化实验报告)_

---

### 一、远程服务器连接与环境配置

#### 1.1 连接远程服务器（使用内置 Remote SSH）

> **注意**
>
> ：请直接使用 Qoder 原生内置的远程连接功能，
>
> **不要**
>
> 额外安装微软官方的
>
> `Remote - SSH`
>
> 插件（可能因授权限制报错）。

1. **打开连接面板**：点击 Qoder 窗口左下角的远程连接图标（`><`），或打开左侧边栏的 **Remote Explorer（远程资源管理器）**。

2. **添加主机**：选择 **Connect to Host** → **Add New SSH Host**，输入 `ssh 用户名@服务器IP -p 端口号`，保存到默认的 `~/.ssh/config`。

3. **建立连接**：在主机列表中点击连接，输入密码或使用免密密钥登录，随后在远程服务器上打开你的项目根目录。

4. **避坑提示**：
   - 建议使用免密密钥登录；若密钥设了 Passphrase，推荐配合 `ssh-agent` 免重复输入，而非直接去掉 Passphrase（无口令密钥一旦私钥泄露即等于服务器失守）。
   - 远程连接后，Qoder 运行在服务器端，**所有开发规范（Rules）和技能（Skills）都必须放置在远程服务器的项目目录中**。

#### 1.2 环境前置检查（首次配置必读）

在执行任何安装脚本之前，先在远程终端确认以下依赖，共用 GPU 服务器最常见的卡点都在这里：

```
node -v        # 需 ≥ v22.20（skills CLI 硬性要求）；缺失可用 nvm 安装：
               # curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash && nvm install 22
git --version  # 团队共享 .qoder/ 需要 Git
nvidia-smi     # 查看驱动支持的 CUDA 上限，据此选择 PyTorch 安装命令（如 cu121 / cu124）
```

**HuggingFace 下载加速（微调场景必备）**：国内服务器建议写入 `~/.bashrc`：

```
export HF_ENDPOINT=https://hf-mirror.com
```

#### 1.3 标准项目配置目录结构

建议在**远程项目根目录**下建立如下结构（`.qoder/` 随 Git 提交供团队共享，且不污染服务器共用账号）：

```
your-project/
├── .qoder/
│   ├── skills/                      # 项目级技能（可随 Git 共享）
│   └── rules/
│       └── algorithm-standards.md  # 算法铁律（见第七节）
├── .gitignore                      # 排除 data/ checkpoints/ experiments/
├── data/                           # 大数据集（不进 Git）
├── models/                         # 网络结构代码
├── experiments/                    # 每次实验的日志与配置备份（不进 Git）
├── reports/                        # 实验汇报产物 docx/pptx/xlsx（进 Git，禁止含患者信息）
└── tests/                          # pytest 单元测试（Dummy Tensor）
```

#### 1.4 技能生效范围：项目级 vs 用户级

Qoder 技能分两级加载，**同名技能项目级优先于用户级**：

| 级别   | 路径                                    | 生效范围               |
| ------ | --------------------------------------- | ---------------------- |
| 项目级 | `.qoder/skills/{skill-name}/SKILL.md`   | 仅当前项目             |
| 用户级 | `~/.qoder/skills/{skill-name}/SKILL.md` | 当前用户的**所有项目** |

Rules（`.qoder/rules/`）同理为项目级。

**应用到其他项目的三种方式**：

1. **全局安装（个人日常最方便）**：skills CLI 加 `-g`，装到用户级目录一次生效所有项目：

```
npx -y skills add K-Dense-AI/claude-scientific-skills --skill pydicom -a qoder -g
npx -y superpowers-zh --global --tool qoder
```

⚠️ **共用账号慎用**：若多人共用同一 Linux 账号，装进 `~/.qoder/` 会影响所有人，此时应保持项目级安装。

1. **随 Git 仓库共享（团队协作）**：把 `.qoder/` 提交进仓库，队友 clone 后 Reload Window 即生效，零额外操作。

2. **模板复制**：新项目直接 `cp -r old_project/.qoder new_project/`，再按需删减。

**推荐策略**：底座类技能（Superpowers、fine-tuning、pydicom 等）装用户级全局，所有项目共用；项目特定的规范和规则留在项目级，随 Git 走。这样既免重复安装，又保留各项目的定制空间。

### 二、核心 Skills 一键安装与作用速查

#### 2.1 远程终端一键安装脚本

连接远程服务器后，按 `` Ctrl + ` `` 打开远程终端，**确认已进入项目根目录**（勿在 `~` 下执行，superpowers-zh v1.2.1+ 会拒绝并提示）：

```
# 1. 安装工程底座 Superpowers（写入 .qoder/skills/ 与 .qoder/rules/）
npx -y superpowers-zh --tool qoder

# 2. 安装 NLP / 大模型微调技能（--skill 每次只接一个技能名，多个技能需重复传参）
npx -y skills add Orchestra-Research/AI-research-SKILLs --skill fine-tuning -a qoder -y
npx -y skills add Orchestra-Research/AI-research-SKILLs --skill post-training -a qoder -y

# 3. 安装医学 DICOM 与高性能数据处理技能
npx -y skills add K-Dense-AI/claude-scientific-skills --skill pydicom -a qoder -y
npx -y skills add K-Dense-AI/claude-scientific-skills --skill polars -a qoder -y

# 4. 安装跨对话实验追踪技能
npx -y skills add OthmanAdi/planning-with-files -a qoder -y

# 5. 安装 Excel 汇总表与 Word 实验报告自动生成技能
npx -y skills add anthropics/skills --skill xlsx -a qoder -y
npx -y skills add anthropics/skills --skill docx -a qoder -y

# 6. 验证安装结果
ls .qoder/skills/
```

```
for dir in .claude/skills .agents/skills; do
  [ -d "$dir" ] && cp -rn "$dir"/* .qoder/skills/
done
[ -d .claude ] && mv .claude ".claude.bak.$(date +%s)"
[ -d .agents ] && mv .agents ".agents.bak.$(date +%s)"
```

**生效动作**：按 `Ctrl+Shift+P`（Mac 为 `Cmd+Shift+P`）执行 `Developer: Reload Window`。在对话框输入 `/` 看到技能列表即表示成功。

#### 2.2 推荐增补技能（按需选装）

以下技能覆盖科研链路的出图、写作、汇报环节，按需挑选，**不建议整库安装**（库内有 135+ 技能，整装会摊薄技能匹配精度）：

```
# 论文级图表（实验曲线、热力图按期刊规范出图）
npx -y skills add K-Dense-AI/claude-scientific-skills --skill matplotlib -a qoder -y
	npx -y skills add K-Dense-AI/claude-scientific-skills --skill scientific-visualization -a qoder -y

# 学术写作与投稿自查（写论文 / 返修阶段）
npx -y skills add K-Dense-AI/claude-scientific-skills --skill scientific-writing -a qoder -y
npx -y skills add K-Dense-AI/claude-scientific-skills --skill peer-review -a qoder -y

# 组会 PPT（补齐报告三件套）
npx -y skills add anthropics/skills --skill pptx -a qoder -y
```

想先浏览生态里有什么可用技能：`npx skills find <关键词>`。

#### 2.2.1 跨会话记忆与代码质量增补（claude-mem /code-simplifier）

```
# 跨会话持久记忆：claude-mem（thedotmack/claude-mem），仓库自带 30+ 独立技能，--skill 每次只接一个
# 技能名以仓库实际为准（skills CLI 报 No matching skills 时会列出全部可用名，照着改即可）
npx -y skills add thedotmack/claude-mem --skill mem-search -a qoder -y
# 跨会话记忆检索（“上次这个问题怎么解决的？”）
npx -y skills add thedotmack/claude-mem --skill smart-explore -a qoder -y  # AST 结构化代码浏览（tree-sitter），省 token

# 代码简化与重构（getsentry/skills，源自 Anthropic 官方，纯提示词技能、零运行时依赖）
npx -y skills add getsentry/skills --skill code-simplifier -a qoder -y

# 代码评审清单（安全 / 性能 / 测试覆盖，配合第七节提交确认流程，在 commit 前自查）
npx -y skills add getsentry/skills --skill code-review -a qoder -y
```

#### 2.2.2 算法开发向科研技能增补（K-Dense 科研技能库精选）

```
# 机器学习与统计基座
npx -y skills add K-Dense-AI/scientific-agent-skills --skill scikit-learn -a qoder -y         # 经典 ML：特征工程 / 模型评估规范
npx -y skills add K-Dense-AI/scientific-agent-skills --skill statsmodels -a qoder -y          # 统计检验 / 回归 / ANOVA，消融显著性分析用
npx -y skills add K-Dense-AI/scientific-agent-skills --skill experimental-design -a qoder -y # 实验设计：随机化 / 分层 / 样本量估计，规范 5 折消融方案

# 文献检索与选题灵感（对应场景 2 的“找改进灵感”环节）
npx -y skills add K-Dense-AI/scientific-agent-skills --skill paper-lookup -a qoder -y         # PubMed / arXiv / OpenAlex 等 10+ 库统一检索
npx -y skills add K-Dense-AI/scientific-agent-skills --skill literature-review -a qoder -y    # 系统性综述：检索覆盖与证据缺口跟踪
npx -y skills add K-Dense-AI/scientific-agent-skills --skill hypothesis-generation -a qoder -y # 从文献缺口生成可验证的研究假设

# 可选：PyTorch Lightning 工程化训练（若项目迁移到 Lightning 管线再装）
npx -y skills add K-Dense-AI/scientific-agent-skills --skill pytorch-lightning -a qoder -y
```

#### 2.3 生效验证与故障排查

技能没触发时按此顺序排查：

| 现象                 | 排查步骤                                                                                      |
| -------------------- | --------------------------------------------------------------------------------------------- |
| `/` 列表里看不到技能 | 是否执行过 **Reload Window** → `ls .qoder/skills/` 确认文件物理存在 → 不存在则重跑安装命令    |
| 文件存在但不自动触发 | 打开对应 `SKILL.md` 查看 description 的触发条件，改用 `/skill-name` 手动触发                  |
| 多项目间表现不一致   | 检查是否同名技能同时存在于用户级与项目级（项目级优先，可能覆盖了新版）                        |
| 想卸载 / 更新        | `superpowers-zh --uninstall` 卸载底座；其它技能直接删除 `.qoder/skills/<name>/` 目录后 Reload |

**精简建议（防止技能列表摊薄匹配精度）**：Superpowers 全家桶自带 20+ 技能，日常算法开发只需保留高频核心（`brainstorming` / `test-driven-development` / `systematic-debugging` + 中文四件套中的 `chinese-code-review`、`chinese-commit-conventions`）；其余工作流技能（`executing-plans` / `writing-plans` / `workflow-runner` / `dispatching-parallel-agents` / `subagent-driven-development` / `using-git-worktrees` / `finishing-a-development-branch` / `verification-before-completion` / `using-superpowers` / `writing-skills` / `diagnosing-superpowers` / `mcp-builder` / `receiving-code-review` / `requesting-code-review` 等）触发场景与本手册工作流重叠或依赖多 agent 编排，建议删掉对应 `.qoder/skills/<name>/` 目录；`code-review` 与 `chinese-code-review` 二选一，`requesting-code-review` 可并入其中。claude-mem 的 `mem-search` / `smart-explore` 在 Qoder 无后端不生效（见 2.2.1），可删可留。

#### 2.4 核心 Skills 简要与作用

| 技能名称                                                       | 所属类别               | 核心作用与适用场景                                                                                                                 | 调用方式                                     |
| -------------------------------------------------------------- | ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------- |
| `/brainstorming`                                               | 工程底座 (Superpowers) | **苏格拉底式需求澄清与架构设计**。写代码前强制先提问确认维度、显存和接口，给出 2\~3 套备选方案权衡并输出设计文档。                 | 自动触发或输入 `/brainstorming`              |
| `/test-driven-development`                                     | 工程底座 (Superpowers) | **测试驱动开发（TDD）**。强制先写假数据（Dummy Tensor）单元测试验证 Shape、梯度回传（无 `NaN`），测试通过再写实现代码。            | 自动触发或输入 `/test-driven-development`    |
| `/systematic-debugging`                                        | 工程底座 (Superpowers) | **系统化根因排错**。遇到 `CUDA OOM`、多卡卡死、梯度爆炸时，按 “假设→验证→定位” 排查，禁止盲目乱改代码。                            | 报错时自动触发或输入 `/systematic-debugging` |
| `fine-tuning` `post-training`                                  | NLP / 大模型           | 规范 LoRA/QLoRA/SFT 与 DPO 对齐训练（`PEFT`/`TRL`/`DeepSpeed`），自动检查词表、Chat Template 错位及显存估算。                      | 涉及微调时自动触发                           |
| `pydicom` _(+ MONAI 规范)_                                     | 医学影像 / CV          | 安全解析 DICOM 元数据、窗宽窗位（HU 截断）与隐私脱敏；结合规范确保 3D 体数据（`.nii.gz`）空间坐标对齐及按 `PatientID` 划分防泄露。 | 处理医学数据时自动触发                       |
| `polars`                                                       | 大数据处理             | 处理海量图文对、医疗元数据或百万级表格清洗时，优先使用 `Polars` 流式处理替代单线程 `Pandas`，防止内存溢出。                        | 处理大表格 / 清洗数据时自动触发              |
| `planning-with-files`                                          | 实验记录追踪           | 跨对话在项目内维护 `task_plan.md`（计划）、`findings.md`（消融实验对比表）和 `progress.md`，防止长对话遗忘最优配置。               | 输入 `/planning-with-files` 或点名调用       |
| `xlsx` & `docx`                                                | 实验报告生成           | 自动读取多折交叉验证日志，计算 `Mean ± Std` 生成高亮 **Excel 指标总表**，并结合曲线与 Bad Case 截图排版导出 **Word 汇报文档**。    | 要求生成表格或报告时自动触发                 |
| `matplotlib` `scientific-visualization`                        | 论文级图表             | 按期刊规范（字体、分辨率、配色）生成实验曲线、热力图等出版级图表。                                                                 | 要求画图时自动触发                           |
| `scientific-writing` `peer-review`                             | 学术写作               | 证据可溯源的学术写作；投稿前按方法论、统计、报告规范自查稿件。                                                                     | 写论文或返修时触发                           |
| `pptx`                                                         | 组会汇报               | 读取实验指标自动生成结构化幻灯片，与 `xlsx`/`docx` 组成报告三件套。                                                                | 要求做 PPT 时自动触发                        |
| `code-simplifier`                                              | 代码质量               | 简化与重构近期修改的代码（清晰度 / 一致性 / 可维护性），保证功能不变，优先显式写法而非技巧性写法。                                 | “简化代码 / 提升可读性 / 重构” 时触发        |
| `code-review`                                                  | 代码质量               | 按安全（注入 / 越权）、性能（N+1、无界循环）、测试覆盖清单评审改动，适合 commit 前自查。                                           | 评审 / Review 改动时触发                     |
| **claude-mem 系列**（`mem-search` / `smart-explore`）        | 跨会话记忆             | 跨会话记忆检索与 AST 结构化浏览；**Qoder 无后端运行时不生效**（见 2.2.1 边界说明），本地 Claude Code 可用完整功能。                | 检索历史会话时触发（仅 Claude Code）         |
| `scikit-learn` / `statsmodels`                                 | 机器学习 / 统计        | 规范特征工程、模型评估与统计检验，消融结果的显著性分析（配对 t 检验等）有据可依。                                                  | 经典 ML 建模或统计分析时触发                 |
| `experimental-design`                                          | 实验设计               | 随机化、分层、样本量估计等方法规范，用于设计 5 折消融与对照实验方案。                                                              | 设计实验方案时触发                           |
| `paper-lookup` / `literature-review` / `hypothesis-generation` | 文献与选题             | PubMed/arXiv/OpenAlex 统一检索、系统性综述与证据缺口分析、从缺口生成可验证假设，为改进方案提供文献依据。                           | 查文献 / 综述 / 找选题时触发                 |

---

### 三、核心研发场景沟通与实现工作流

#### 3.0 通用约定：Git 提交确认机制（所有场景先读这个）

所有场景中产生的代码修改，统一走 **“提议 → 确认 → 提交”** 三步：

1. **提议**：Qoder 完成一个语义单元的改动后，主动列出改动文件清单（`git status` / `git diff --stat` 概览），并按 Conventional Commits 起草 commit message；

2. **确认**：**必须等你明确答复（如 “可以提交”/“message 改成 xxx”）后才能执行;**`git commit`—— 这是硬性规则，Qoder 无权自动提交；

3. **提交**：确认后执行提交；`git push`**;到共享远端前需再次单独确认**。

commit message 格式（Conventional Commits，中文描述）：

```
<type>(<scope>): <做什么 / 为什么>

[可选正文：实验编号、关键指标变化、测试状态]
```

常用 type /scope 速查：

| type       | 用途            | 示例                                           |
| ---------- | --------------- | ---------------------------------------------- |
| `feat`     | 新模块 / 新功能 | `feat(models): 新增3D边缘注意力模块`           |
| `fix`      | 缺陷修复        | `fix(loss): 修复 Dice 除零 NaN（加 eps=1e-6）` |
| `test`     | 测试补充        | `test(models): 补充全 0 Mask 极端场景用例`     |
| `docs`     | 文档 / 实验记录 | `docs(findings): 记录方案A消融结果`            |
| `refactor` | 重构            | `refactor(dataset): 抽取公共 5 折划分逻辑`     |
| `chore`    | 环境 / 杂项     | `chore(deps): 锁定 torch 2.5.1+cu121 环境`     |

scope 建议与项目目录对应：`models` / `data` / `train` / `report` / `deps` 等。

**提交粒度三原则**：

- 一次提交 = 一个可独立回滚的语义单元；模块代码与对应测试**一起提交，不拆开**；

- 实验大产物（checkpoints、数据）不进 Git（见第五节 `.gitignore`），只提交代码、配置和 findings 记录；

- 训练配置变更与代码变更**分开提交**，便于复现实验时精确回退到某个版本。

#### 场景 1：当你有一个【新想法 / 新模块 / 新 Loss】时

**核心策略**：不要直接让 AI 写完整代码，走 `/brainstorming`**（定接口） →;**`/test-driven-development`**（跑 Dummy Tensor 测梯度） →;**`planning-with-files`**（记实验表）** 闭环。

1. **第 1 步：接口与可行性访谈**

> **指令模板**
>
> ：
> `/brainstorming 我想在 models/ 下新增一个 [模块名，如：3D 边缘注意力模块]，输入形状为 (B, 1, 96, 96, 96)，单卡显存上限 [如：24G]。请结合当前项目代码结构和算法规范，先向我提问澄清接口与显存细节，再给出 2 套轻量化设计方案。`

1. **第 2 步：Dummy Tensor 测试驱动实现**

> **指令模板**
>
> ：
> `/test-driven-development 请按刚才确认的方案实现该模块（或自定义 Loss）。先在 tests/ 下编写 pytest 脚本，用随机 Dummy Tensor（包含全 0 极端 Mask 和 bf16 混合精度场景）验证前向 Shape、Loss 数值稳定性及所有参数梯度均非空且无 NaN，测试全绿后再集成进训练脚本。`

2. **第 3 步：登记消融实验**

> **指令模板**
>
> ：
> `请使用 planning-with-files 更新 findings.md，新增本次消融实验记录，并生成固定随机种子的启动命令（日志输出至 experiments/）。`

3. **第 4 步：确认后提交代码**

> **指令模板**
>
> ：
> `TDD 测试已全绿。请列出本次改动文件并起草 commit message（模块与对应测试一起提交），等我确认后再执行 git commit。`

Qoder 的提议应形如下例，**你确认前不落库**：

```
改动文件：
  models/edge_attention.py     (新增 +86 行)
  tests/test_edge_attention.py (新增 +42 行)
建议 message：
  feat(models): 新增3D边缘注意力模块（Dummy Tensor 测试全绿）
```

---

#### 场景 2：当你遇到【Bad Case / 指标瓶颈】想找改进灵感时

**核心策略**：喂给 Qoder **“具体现象 + 指标短板 + 硬件限制”**，利用 `/brainstorming` 逆向分析根因并孵化候选模块。

1. **第 1 步：误差分析与瓶颈诊断**

> **指令模板**
>
> ：
> `/brainstorming 这是我当前 Baseline 在验证集上的瓶颈：[例如：大病灶 Dice 0.88，但直径小于 5mm 的微小病灶漏检严重，HD95 偏高；或边界锯齿明显]。请读取我当前的 models/baseline.py，从感受野、下采样信息损失和损失函数权重三个维度分析 3 个可能原因，并针对每个原因给出 1 个轻量化、可即插即用的改进方案（附显存增量评估）。`

2. **第 2 步：一问一答打磨细节**

- Qoder 会基于你的网络结构向你反问（如：“模块插在 Encoder 浅层还是 Skip-Connection 处？”、“是否允许增加多尺度监督分支？”）。你只需用自然语言回答，即可共同敲定最适合当前数据的改法。

1. **第 3 步：存入灵感池并逐个验证**

> **指令模板**
>
> ：
> `把刚才讨论的 [方案 A] 和 [方案 B] 存入 planning-with-files 的 findings.md 候选池中。现在我们先对方案 A 使用 /test-driven-development 进行编码与梯度验证。`

1. **第 4 步：结果入库并确认提交**

> **指令模板**
>
> ：
> `方案 A 验证完成。请把消融结果更新进 findings.md，并列出全部改动、起草 commit message，等我确认后再执行。`

- 记录类提交：`docs(findings): 方案A消融——Dice 0.882→0.894，登记为当前最优`

- 若改进代码已合入主干：`feat(models): 合入多尺度监督分支`，正文写明指标变化（如 “小病灶检出率 +3.1%”）与验证集编号。

---

#### 场景 3：标准【日常算法开发全流程】SOP

在日常推进一个完整课题或项目时，按以下 5 步与 Qoder 协作。**每个阶段末尾都有对应的 Git 提交节点，均需你确认后执行**：

1. **阶段一：数据探查与防泄露清洗（调用;**`pydicom`**;**`polars`**）**

- **对话指令**：扫描`/data/dataset/`;下的原始数据，使用;_`polars`_;统计样本分布与缺失值。按;_`PatientID`_;进行 5 折分层划分（严禁切片级泄露），并先打印前 3 条样本的 Shape、Spacing 和数值范围供我确认。”\*

- **提交节点**：管线代码确认后提交 → `feat(data): PatientID 分组 5 折划分管线（防切片级泄露）`。数据本身不进 Git，只提交划分逻辑与划分结果清单（folds.csv，**须用匿名化 ID**，原始 PatientID 不得出现在任何入库文件中）。

1. **阶段二：架构设计与计划拆解（调用;**`/brainstorming`**;+;**`planning-with-files`**）**

- **对话指令**：_“_`/brainstorming`_;我要搭建一个 \[任务描述，如：多模态 3D 病灶分割与良恶性分类联合网络]，请先确认输入输出规范，然后用;_`planning-with-files`_;生成;_`task_plan.md`_;拆解开发步骤。”_

- **提交节点**：`docs(plan): 拆解多模态联合网络开发计划`——task_plan.md 是后续回溯设计决策的依据，确认后即入库。

1. **阶段三：核心模块 TDD 编码（调用;**`/test-driven-development`**）**

- **对话指令**：_“_`/test-driven-development`_;按计划逐步实现 Dataset、网络前向与复合 Loss，每写完一个模块先用 Fake Tensor 跑通;_`pytest`_;测试。”_

- **提交节点**：每完成一个模块且 pytest 全绿，即提议一次提交（模块 + 测试同一 commit），如 `feat(models): 实现复合 Dice+Focal Loss`。**不要攒到最后一次性提交**—— 单模块粒度才能精确回滚定位回归。

1. **阶段四：训练排错与调优（调用;**`/systematic-debugging`**）**

- **对话指令**：_“_`/systematic-debugging`_;训练到第 3 个 Epoch 出现;_`[粘贴报错日志或 Loss 变 NaN 现象]`_，请按科学排错流程定位根因，先写最小复现脚本验证后再修改主代码。”_

- **提交节点**：`fix(loss): 修复复合 Loss 数值溢出（根因：fp16 下未转 FP32）`，正文附最小复现脚本路径与根因分析，方便日后同类问题检索。

1. **阶段五：日志汇总与自动出报告（调用;**`xlsx`**;+;**`docx`**;+;**`matplotlib`**）**

- **对话指令**：读取`experiments/`;下 5 折交叉验证的日志，使用;_`xlsx`_;技能生成包含每折 Dice、HD95、AUC 及;_`Mean ± Std`_;的对比总表；用;_`matplotlib`_;绘制训练 / 验证 Loss 曲线与 Bad Case 对比图；再调用;_`docx`_;技能，结合曲线和表现最差的 5 个 Bad Case 生成一份结构完整的 Word 实验汇报文档。”

- **提交节点**：汇报产物存入 `reports/` 后提交 → `docs(report): 5 折交叉验证实验汇报 v1`。**报告中的截图与表格不得含患者可识别信息**（Bad Case 图先脱敏）。

---

#### 场景 4：当你需要【变更环境 / 安装新依赖】时

环境是可复现性的一部分，依赖变更同样要走确认提交流：

1. **第 1 步：兼容性评估（先评估后动手）**

> **指令模板**
>
> ：
> `我需要在当前环境安装 [包名 + 版本，如 flash-attn 2.7.0]。请先检查它与现有 torch / CUDA 版本的兼容性，给出安装命令、预期影响（其它包是否会被升降级）与回滚方式，经我确认后再执行。`

1. **第 2 步：锁定并提交依赖**

   安装成功且训练冒烟测试通过后：

> **指令模板**
>
> ：
> `依赖已就绪。请生成 requirements.lock（pip freeze）并起草 commit message，等我确认后提交。`

- 提交示例：`chore(deps): 锁定 flash-attn 2.7.0（torch 2.5.1+cu121 兼容验证通过）`

- 配合第七节铁律：变更前的环境快照自动备份至 `experiments/<日期_实验名>/`，出问题可对照回退。

---

### 四、长训练任务保活与 GPU 资源管理

远程开发与本地最大的差异：**断线不能中断训练**。

#### 4.1 tmux 保活（长训练标准姿势）

```
tmux new -s train           # 新建名为 train 的会话，在其中启动训练
python train.py --config xxx.yaml
# 按 Ctrl+B 再按 D 分离会话（训练继续跑）
tmux ls                     # 断线重连后查看会话
tmux attach -t train        # 恢复会话，实时看日志
tail -f experiments/*/train.log   # 不进 tmux 也能实时看日志
```

#### 4.2 断点续训铁律

所有训练脚本必须按 epoch/step 保存 checkpoint，并支持 `--resume` 自动从最近 checkpoint 恢复 —— 配合固定随机种子（见第七节），断线重跑不产生结果漂移。

#### 4.3 端口转发看 TensorBoard

Qoder（VS Code 系）自带端口转发：服务器上 `tensorboard --logdir experiments/ --port 6006` 启动后，在 Qoder 的 **端口（Ports）** 面板转发 6006，本地浏览器打开 `localhost:6006` 即可。命令行方式等价于：

```
ssh -L 6006:localhost:6006 用户名@服务器IP -p 端口号
```

#### 4.4 共用服务器 GPU 礼仪

```
gpustat                    # 或 watch -n 1 nvidia-smi，查看各卡占用
CUDA_VISIBLE_DEVICES=2,3 python train.py   # 只用空闲的 2、3 号卡
```

- 启动训练前确认目标卡空闲，**严禁抢占他人正在使用的卡**。

- 训练异常退出后用 `nvidia-smi` 确认进程已死、显存已释放，不留僵尸进程占卡。

- 长期空跑的验证脚本在排期外避开高峰时段。

---

### 五、数据传输与仓库卫生

#### 5.1 大数据集上传（严禁走 Git）

```
# 断点续传 + 压缩 + 显示进度，适合 DICOM / .nii.gz 等大目录
rsync -avP --partial ./local_dataset/ 用户名@服务器IP:/data/myproject/dataset/
```

数据放服务器的 `/data/` 等大容量盘，不要放 home（常有配额限制）。

#### 5.2 `.gitignore` 模板

```
# 大文件不进 Git
data/
checkpoints/
*.nii.gz
*.dcm
*.pt
*.pth

# 实验产物不进 Git（含患者相关信息的日志尤其如此）
experiments/

# reports/ 不排除——汇报产物随 Git 共享，但禁止包含患者可识别信息

# 但 .qoder/ 必须提交（团队共享技能与规则）
!.qoder/
```

---

### 六、常见报错 FAQ 速查

| 症状                                | 快速处理                                                                                                                                       |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| **CUDA out of memory**              | 三板斧依次尝试：① batch 减半；② 开混合精度（AMP/bf16）；③ 梯度累积等效扩大 batch。仍 OOM 则用 `/systematic-debugging` 检查是否有中间变量未释放 |
| **显存碎片化（间歇性 OOM）**        | 启动前 `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`                                                                               |
| **Loss 变 NaN**                     | `/systematic-debugging` 按 “假设→验证→定位” 排查：学习率过大 / 除法和 `log` 未加 `eps` /fp16 溢出，先写最小复现脚本再改主代码                  |
| **HuggingFace 模型下载失败 / 超慢** | 确认已 `export HF_ENDPOINT=https://hf-mirror.com` 并重开终端                                                                                   |
| **技能装了不触发**                  | 见 2.3 节排查表                                                                                                                                |
| **claude-mem 技能在 Qoder 不生效**  | 属预期行为：skills CLI 只装 SKILL.md 指令，其 MCP 后端不支持 Qoder；跨实验追踪用 `planning-with-files` 代替（见 2.2.1）                        |
| **远端 home 磁盘满**                | Qoder 的远端 Server 组件会积累数百 MB：清理用户目录下 IDE Server 的旧版本缓存目录；conda 清理 `conda clean --all`；pip 缓存 `pip cache purge`  |
| **断线后训练死了**                  | 说明没跑在 tmux 里，重跑时先按 4.1 节建会话；日常养成 checkpoint + `--resume` 习惯                                                             |

---

### 七、建议固化进 `.qoder/rules/algorithm-standards.md` 的核心铁律

为保证所有 Skills 在产出代码时自动遵守你的底线，建议在规则文件中保留以下条款：

1. **空间与数据安全**：医学影像变换必须保留并还原 `Spacing` 与 `Affine` 矩阵；Train/Val 划分必须基于 `PatientID` 分组。

2. **数值稳定性**：自定义 Loss 涉及除法、`log`、`sqrt` 时必须加 `eps=1e-6`，并在计算前转为 `.float()`（FP32）防混合精度溢出。

3. **可复现性**：所有训练脚本必须统一固定 `random`、`numpy`、`torch` 的随机种子，并在启动时自动备份当前配置文件与指标日志至 `experiments/<日期_实验名>/`。

4. **数据隐私（医学场景必加）**：患者数据不出服务器 —— 原始 DICOM / 病例数据严禁下载到本地、严禁提交进 Git；DICOM 入库前必须完成隐私脱敏（去掉 `PatientName`、`PatientID` 等标识 Tag）。

5. **断点续训**：训练脚本必须按 epoch 存 checkpoint 并支持 `--resume`，恢复时同时恢复优化器状态、scheduler 进度与 RNG 状态。

6. **进程卫生**：训练异常退出后必须确认 GPU 进程与显存已释放，不留僵尸进程。

7. **提交确认**：所有 `git commit` 由 Qoder 起草（改动文件清单 + 建议 message），**用户确认后方可执行**；严禁自动 commit / 自动 push，push 共享远端前需单独确认；模块代码与对应测试必须同一提交，实验大产物（数据、checkpoint）不进 Git。
