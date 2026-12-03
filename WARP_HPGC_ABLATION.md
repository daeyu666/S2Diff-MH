# Warp 条件下 HPGC 开关 × 扩散输出的 2×2 消融

`ablate_warp_hpgc.py` 一次评测四组，不重复生成四套观测或反向轨迹：

|扩散输出|HPGC|使用的 refiner|
|---|---|---|
|state|off|不调用|
|state|on|用原始递推输出训练的 mixed/Warp HPGC|
|terminal_correction|off|不调用|
|terminal_correction|on|用校正输出训练的 mixed/Warp HPGC|

每个观测只估计一次几何、执行一次 T 步反向迭代，获得原始 state 和最后预测，再计算 Terminal Correction。四组共用相同 LR-HSI、HR-MSI、估计几何、diffusion 权重、随机形变和评分区域。两种 HPGC 输入分别重新计算物理残差及其投影；不复用 state 的 R_phy。

这次是 **Warp 消融**，不能拿独立 Registered 条件下训练的 refiner 直接充当 Warp HPGC。脚本加载已有 mixed/Warp Full 权重，不运行此前 Registered 的五项结构消融，也不重新训练网络。

## 命令

在 S2Diff-MH 目录：

```bash
python ablate_warp_hpgc.py \
  --dataset PaviaU \
  --data_root ./data/raw \
  --geometry_checkpoint ./checkpoints/cdrdi_stage1/PaviaU_recursive_k6_finalonly_500ep_lr1e4.pth \
  --geometry_steps 9 \
  --diffusion_checkpoint ./checkpoints/cdrdi_stage2/PaviaU_estimated_deform_diffusion_k9_60ep.pth \
  --state_refiner_checkpoint ./checkpoints/innovation3_gigi_cdrdi/PaviaU_innovation3_gigi_cdrdi_full_k9_150ep.pth \
  --terminal_refiner_checkpoint ./checkpoints/innovation3_gigi_cdrdi/PaviaU_innovation3_gigi_cdrdi_full_k9_150ep_terminal_correction.pth \
  --protocol legacy \
  --cases 10 \
  --max_samples 0 \
  --seed 10 \
  --device cuda:0 \
  --output_dir ./outputs/ablation_warp_hpgc/PaviaU_state_and_terminal_correction
```

默认就是上述权重组合、PaviaU、K=9、T=12、base64、spectral_hidden8、HPGC hidden64/heads4。若旧 state refiner 的实际文件名不同，只调整 `--state_refiner_checkpoint`；需确认它确实使用同一 CDRDI/diffusion 权重训练。不能用一份 Terminal Correction refiner 同时代替两个模式。

已有两份对应权重即可直接评测，不新增训练。旧 state checkpoint 缺少 `diffusion_output` 元数据时按 state 解释；Terminal Correction checkpoint 必须明确记录该模式。会校验模式、架构、采集设置及训练时记录的两份基础权重路径，具备历史哈希时也校验内容。不符合这些条件会停止，不静默换模型。

默认 `legacy` 沿用之前端点诊断：每个测试 patch 使用 `seed+70000` 重置的随机形变序列，10 个 case，最大平移 4 px、旋转 2°、局部形变 4 px、控制网格 5×5、Jacobian 下界 0.5。`--max_samples 0` 评测全部测试 patch。四组的共同评分区域由几何和采集支持决定，与输出误差无关。

若要扩为该序列下的 100 组，可用 `--cases 100` 并换输出目录。也支持 `--protocol main_table --cases 10`，默认 10 个独立 geometry seeds × 每种子 10 个 case，共 100 组；不要混用两个协议的旧结果。

## 输出

`comparison.csv` 是可以直接用于表格的四行汇总，包含：

- `Diffusion_output`、`HPGC`。
- 完整测试 patch 上的 PSNR、SAM、ERGAS、SSIM、CC、RMSE。
- 共用 ROI 上的 PSNR、SAM、ERGAS，及未裁剪输出计算的 E_H/E_M。
- 样本数量、每 patch 的 case 数和明确标注的观测间标准差。

其他文件：

- `hpgc_gains.csv`：每种输出模式下，开启 HPGC 的平均增益与改善比例。
- `paired_hpgc_changes.csv`：逐观测的 HPGC 开关变化。
- `summary.csv` / `per_sample.csv`：完整汇总与逐观测指标。
- `traces.json`：共享观测哈希与几何诊断。
- `manifest.json`：四份权重的路径、SHA256、训练元数据、源代码版本和完整评测条件。
- `warp/*.npz`：四组重建、观测、几何、统一 masks、原始 state 与 P1。
- `oracle_controls.json`：零／非零残差下的原始及校正端点检查。

PSNR gain / SAM reduction / ERGAS reduction 为正表示 HPGC 改善；E_H_change / E_M_change 为正表示相应观测残差增加。没有预设哪个分支必须占优。

`state` 内的 on/off、`terminal_correction` 内的 on/off 分别衡量该模式加入已训练 HPGC 的收益。两种完整模型之间同时改变基础输出和匹配的 refiner 权重，因此不能把其差值全部归因为终端校正；终端校正本身由之前的无 HPGC 三输出对照单独验证。

普通生产推理、Registered 消融及 `compare_terminal_outputs.py` 均保持原行为。

新增：可用 `--diffusion_output terminal_correction` 只选择该输出，不再要求 state 权重。另传入 `--residual_refiner_checkpoint` 可增加普通同参数量 Residual 的第三行；训练与测试命令见 [MIXED_RESIDUAL_MATCHED.md](MIXED_RESIDUAL_MATCHED.md)。原来的双模式四行命令保持有效。

## SAM_HIGH / SAM_LOW

终端日志、`per_sample.csv`、`summary.csv` 和 `comparison.csv` 现在包含 `SAM_HIGH`、`SAM_LOW`（单位为度），HPGC 配对增益及与 Residual 的配对差值也包含对应区域的 SAM 变化。

直接复用原 HPGC 的 `_region_sam`：先去掉一圈边界像素，使用 HR-MSI 的 ranked heterogeneity，在有效光谱角与异质性值上计算分位数阈值；最高和最低各 25% 分别对应 HIGH 和 LOW，并列值按原来的 >= / <= 规则纳入。它不是 E_H/E_M 使用的物理重叠 ROI。默认 `--region_fraction 0.25`，改变分区比例无需重新训练。

旧评测已保存 NPZ 时，可以只补算：

```bash
python ablate_warp_hpgc.py \
  --rescore_only \
  --output_dir outputs/ablation_warp_hpgc/PaviaU_state_and_terminal_correction \
  --region_fraction 0.25 \
  --device cpu
```

将 `output_dir` 替换成已完成的实际目录（包括使用 main_table 或 Residual 的结果目录）。补算使用该目录原来的观测、输出模式和采样协议，不按命令默认值重抽样；不需要原始数据集或任何模型权重。CSV 与 manifest 的区域指标会更新，NPZ 不变，无需 `--overwrite_output`。

CPU/GPU 均可用于补算；若要保持评分设备一致，可指定原来的 CUDA 设备。跨设备可能存在微小浮点舍入差异，原有六项指标不会重算。未来正常运行原评测命令会自动输出两项区域 SAM。
