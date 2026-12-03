# Table X：显式配准的独立适配对照

旧四行同时改变了 acquisition 路径与 predictor 的适配状态，不能将其全部差值归因于算子内形变建模。新增控制为独立训练的 Explicit + Adapted predictor；没有直接复用 Deformation-aware 的最终适配权重。

## 训练协议

`train_paviau_explicit_adapted.py` 从 **Table X 实际使用的 Stage-2D checkpoint** 的 `extra` 读取初始化、最大 epoch 预算、Adam 配置、batch size、损失、时间步采样、形变分布、CDRDI 递推深度、骨干和数据划分配置。缺失关键元数据时停止，不猜测训练预算。

双方共享 Stage-2D 起点（通常为 Stage-2B oracle-adapted predictor）。控制分支从同一起点重新训练，与已有 Deformation-aware 分支使用相同的 Stage-2D 最大预算；不是在 Stage-2D 最终权重上额外训练。CDRDI 冻结，训练中仍由观测估计几何，**Oracle 仅用于最终评测**，与已有 Deformation-aware predictor 的训练条件相同。

控制分支训练路径：

1. 使用 GT 和隐藏的随机形变合成实际 LR-HSI。
2. 冻结 CDRDI 从观测估计几何。
3. 在 LR 网格上逆向重采样该实际 LR-HSI，得到 `registered_lr`。
4. 用 registered physical process 构造观测锚定状态，监督目标仍为干净 HR-HSI。

具体为 `q = L_T^lift(registered_lr)`，`x_t = L_t(X) + q - L_T(X)`。不能将 `registered_lr` 替换成重新从 GT 生成的干净配准观测，否则会绕过显式配准的插值和采集误差。训练与测试复用同一个 LR 逆向重采样实现。

这里控制的是 Stage-2D 适配路径；共享的 Stage-2B 起点本身具有 deformation-aware 预训练历史，论文应明确，不能称为双方从零独立训练。

## 训练命令

在 S2Diff-MH 目录运行。以下沿用旧 Table X 的 Stage-2D 路径；如果表格实际使用另一份权重，必须替换为那一份。

```bash
python train_paviau_explicit_adapted.py \
  --reference_checkpoint ./checkpoints/PaviaU/PaviaU_estimated_deform_diffusion_k9_stage2d_A.pth \
  --data_root ./data/raw \
  --device cuda:0
```

脚本自动使用参考记录中的 `init_checkpoint` 和 `geometry_checkpoint`。权重搬家时可额外传入 `--init_checkpoint 新路径` / `--geometry_checkpoint 新路径`；需保留原文件名。有历史哈希时校验内容；旧参考没有初始化哈希时，仅文件名不足以证明内容一致，需使用原始归档的初始化文件。脚本会明确提示并记录此限制，不冒称已验证原始内容。

加 `--dry_run` 只检查文件和训练配置。新权重保存为：

```text
checkpoints/tablex_explicit_adapted/PaviaU_explicit_adapted.pth
checkpoints/tablex_explicit_adapted/PaviaU_explicit_adapted_last.pth
```

best 按独立验证集 Estimated + Explicit 的 full PSNR 选择，与旧 Stage-2D 同为估计几何、同一指标和评测频率；不使用测试集或 Oracle 测试结果选模型。最大训练预算与选中 checkpoint 的 epoch 分别记录。训练程序拒绝覆盖已有同名控制权重。

验证输出模式继承参考 checkpoint，旧 checkpoint 无此字段时为 `state`，以保持模型选择协议。最终统一改用 `terminal_correction` 重评所有行不改变训练状态和监督目标。

## 统一评测

```bash
python run_paviau_cdrdi_registration_ablation.py \
  --dataset PaviaU \
  --data_root ./data/raw \
  --geometry_checkpoint ./checkpoints/PaviaU/PaviaU_recursive_k6_finalonly_500ep_lr1e4.pth \
  --geometry_steps 9 \
  --diffusion_checkpoint ./checkpoints/PaviaU/PaviaU_estimated_deform_diffusion_k9_stage2d_A.pth \
  --registered_checkpoint ./checkpoints/PaviaU/PaviaU_innovation1_physical_raw_direct.pth \
  --registered_full_checkpoint ./checkpoints/PaviaU/PaviaU_innovation3_gigi_full.pth \
  --explicit_adapted_checkpoint ./checkpoints/tablex_explicit_adapted/PaviaU_explicit_adapted.pth \
  --diffusion_output terminal_correction \
  --cases 10 \
  --seed 10 \
  --device cuda:0 \
  --output_dir ./results/ablation_cdrdi_registration/PaviaU_fair_terminal_correction
```

`geometry_checkpoint` 必须与参考 Stage-2D 训练时使用的 CDRDI 一致。Registered checkpoint 与 registered Full metadata checkpoint 也需指向原表使用的文件。Full checkpoint 仅恢复原 registered baseline 的加载方式，**不执行 HPGC**，不需要训练新 refiner。

这会评测六行：Estimated / Oracle 两种几何，分别搭配 Explicit + Registered、Explicit + Adapted、Deformation-aware + Adapted。每个 case 共享实际 LR-HSI、HR-MSI、形变、有效重叠评分区域和最终输出模式。新增分支不影响原四行的观测或评分区域。每个测试 patch 的形变生成器仍按旧表的 `seed+70000` 重置。

`--cases 10` 沿用旧表诊断协议；如最终论文统一使用 100 组，就改成 `--cases 100`，本次所有六行会一起重测。不能将新增 100 组结果与旧 10 组结果混在同一差值中。

若只复现旧版本，使用 `--diffusion_output state`，并换一个输出目录。默认仍为 state，旧四行命令继续有效；没有提供 `--explicit_adapted_checkpoint` 时不要求新权重。

## 输出与结论边界

- `summary.csv`：显式列出 Geometry / Strategy / Predictor / PSNR / SAM / diffusion_output。
- `summary_extended.csv`：同时报告 SSIM、ERGAS、CC、RMSE。
- `contrasts.csv`：分别对 Estimated / Oracle 计算适配增益、处理方式增益、总增益。
- `per_case.csv`、`per_patch.csv`、`cases.jsonl`：逐样本结果、实际观测哈希、共用有效区域和逆映射诊断。
- `manifest.json`：全部参数、权重 SHA256、训练配置、最终输出模式与选中 epoch。

`Adaptation_gain_dB = Explicit_Adapted - Explicit_Registered`。

`Strategy_gain_dB = DeformationAware_Adapted - Explicit_Adapted`。

第二项才是在匹配适配预算之后比较处理方式的结果，可能为正、零或负，需按实测报告。它比较包含插值、轨迹与适配的完整处理路径，不应解释成排除了所有训练随机性的一项纯代数增益。

现有 42.85 / 43.09 / 44.68 / 45.03 的来源和最终输出版本需要原始 manifest 或统一重评才能确认。代码默认旧行为为 state 不能证明旧数字一定来自该版本；不要将它们直接与 terminal_correction 的新行混用。

验证：PyTorch CPU 上的小型合成数据执行了实际训练、checkpoint 保存/加载、六分支 × 两种输出模式的推理及共享观测/区域检查。正式 PaviaU 数值仍需在具备原始数据和实验权重的服务器上运行。
