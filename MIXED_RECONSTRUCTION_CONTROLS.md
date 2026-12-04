# Single-step Direct / Generic Cold 的 Mixed 从零训练与 100-case 测试

沿用 `train_reconstruction_controls.py`，新增 `--train_condition mixed`。
Registered 默认设置、旧 checkpoint 路径和协议保持兼容。Mixed 的 checkpoint、日志、结果目录单独保存。

## 固定设置与训练

按本轮确认，两个 predictor **从零初始化**，不从各自 Registered 权重继续适配，不加载已有 diffusion predictor 或 HPGC。共同使用预训练且冻结的 CDRDI；“从零”指这里要比较的重建 predictor，不是重训几何前端。

两个 predictor 都是原 Raw-MSI Direct：base64、spectral_hidden8、time_dim256、dropout0、T=12。相同 seed 下初始参数逐元素一致；加载冻结 CDRDI 不消耗 predictor 的初始化随机流。默认 200 epoch、batch4、Adam lr=1e-4、L1 + 0.1 SAMLoss，每个 batch 一次 predictor 前向和一次优化更新。

Mixed 训练的观测为 `Y_H=P_phys W_phi(X)`、`Y_M=R0(X)`。随机形变和当前 mixed 模型一致：identity_probability=.10，其他形变按 alpha∈[.20,1] 缩放，最大 4 px / 2° / 4 px，控制网格5，Jacobian下界.5。合成真实形变不作为 predictor 或 CDRDI 的输入。

```bash
python train_reconstruction_controls.py \
  --stage train --experiment single_step --train_condition mixed \
  --dataset PaviaU --data_root ./data/raw \
  --geometry_checkpoint ./checkpoints/cdrdi_stage1/PaviaU_recursive_k6_finalonly_500ep_lr1e4.pth \
  --geometry_steps 9 --geometry_base_channels 32 \
  --base_channels 64 --spectral_hidden 8 --diffusion_steps 12 \
  --epochs 200 --batch_size 4 --lr 1e-4 \
  --lambda_l1 1.0 --lambda_sam 0.1 --seed 10 --device cuda:0

python train_reconstruction_controls.py \
  --stage train --experiment generic_cold --train_condition mixed \
  --dataset PaviaU --data_root ./data/raw \
  --geometry_checkpoint ./checkpoints/cdrdi_stage1/PaviaU_recursive_k6_finalonly_500ep_lr1e4.pth \
  --geometry_steps 9 --geometry_base_channels 32 \
  --base_channels 64 --spectral_hidden 8 --diffusion_steps 12 \
  --diffusion_output terminal_correction \
  --epochs 200 --batch_size 4 --lr 1e-4 \
  --lambda_l1 1.0 --lambda_sam 0.1 --seed 10 --device cuda:0
```

默认独立验证集上固定10组Warp（与测试种子不同，seed+94000）评测，按 **Warp PSNR** 选择best；不使用正式测试集选模。每5个epoch验证，默认固定200 epoch不早停。若启用早停，应让被比较的所有组使用相同规则。验证同时记录Registered指标供检查。

输出：

```text
checkpoints/mixed_reconstruction_controls/PaviaU/PaviaU_single_step_mixed_direct_seed10.pth
checkpoints/mixed_reconstruction_controls/PaviaU/PaviaU_generic_cold_mixed_terminal_correction_seed10.pth
```

另存 `_last.pth`。续训用相应的 `--resume ..._last.pth --epochs 新的总轮数`，其他设置保持一致；不支持把Registered predictor作为mixed初始化。冻结的CDRDI权重内容、递推深度、SRF、数据和训练设置写入协议并在加载时检查。

Batch 修复：Mixed Cold 的几何绑定于整批样本，按时间步生成训练状态时需保持图像与几何的 batch 对应。已修复 `geometry batch=4 does not match data batch=1`，保持 batch=4 即可；覆盖了不同时间步、重复时间步和末尾不足整批的情况。已完成的 Single-step 不需重训。Generic 首次失败若仅留下同名日志，可仅在 Generic 训练命令加入 `--overwrite` 从头重跑；有有效 `_last.pth` 时优先用 `--resume` 保留进度，不与 overwrite 同用。

## 两组如何使用相同几何信息

冻结CDRDI仅从观测估计 `phi_hat`，共同构造deformation-aware physical终端回投q。不显式逆重采样实际LR-HSI。

Single-step的训练和推理均为 `F_theta(q,Y_M,T)`，只调用一次predictor，没有Cold训练状态、反向迭代或终端校正。

Generic Cold在t=1,...,T-1用普通Gaussian / bicubic downsample / bilinear lift，并使用与物理模型相同的估计形变前向采样与归一化warp adjoint。可记为 `G_t(z)=W_hat^* H_t(W_hat z) / W_hat^* H_t(W_hat 1)`，其中H_t是通用模糊与缩放，分母只依赖几何、尺度和ones。

这样Generic没有丢失中间状态的几何信息，也没有把传感器PSF、探测器积分或物理传感器伴随放入中间轨迹。边界仍按此前控制方式匹配：G_0=I，G_T=L_T^physical,estimated；终端观测和q使用实际物理采集。不能将它描述为整个算法完全不接触物理算子，因为共有端点本身就是物理适配器。

Generic训练：`delta=q-G_T(X)`，`x_t=G_t(X)+delta`，目标X；t=T输入严格等于q。反向更新采用相邻状态差分，默认以Terminal Correction输出。理想predictor条件下，非零终端残差也恢复干净端点。

## 测试：与主表相同的10×10

Mixed测试直接调用已有 `run_multiseed_suite`，不使用legacy的seed+70000采样。两个模型训练好后依次测试：

```bash
for experiment in single_step generic_cold; do
  python train_reconstruction_controls.py \
    --stage test --experiment "$experiment" --train_condition mixed \
    --dataset PaviaU --data_root ./data/raw \
    --geometry_checkpoint ./checkpoints/cdrdi_stage1/PaviaU_recursive_k6_finalonly_500ep_lr1e4.pth \
    --geometry_steps 9 --geometry_base_channels 32 \
    --base_channels 64 --spectral_hidden 8 --diffusion_steps 12 \
    --diffusion_output terminal_correction \
    --cases 10 \
    --geometry_seeds 10001 10002 10003 10004 10005 10006 10007 10008 10009 10010 \
    --seed 10 --eval_seed 1234 --max_samples 0 --device cuda:0
done
```

每个测试patch使用100组Warp，不是1000组。Registered每个patch只测一次，使用同一mixed predictor、identity acquisition并跳过几何估计。两组Warp测试共用完全相同的物理观测、GT、HR-MSI、geometry seeds和reconstruction RNG；推理接口只接收观测。

自动加载各自best，无需其他方法权重。测试需保留相同的训练协议参数；非默认宽度、batch、损失、seed等也需在测试命令中保持一致。

## 汇总结果

两组结果合并到：

```text
outputs/mixed_reconstruction_controls/summary.csv
```

包含Registered六项指标、Warp六项指标的均值与标准差、实际Warp观测数量、预测器参数量及调用次数（Direct=1，Cold=T）。标准差按10个完整测试集种子均值计算，ddof=1，与主表一致，不把100次case当成100个独立种子。

各模型的 `.../<实验名>/main_table/` 内保存summary.csv/json、per_seed.csv、逐种子与逐观测结果、输入哈希和采样条件。可用 `--resume_output` 复用验证通过的已完成种子，或换新 `--output_dir` 重测。

## 物理基线与结论范围

这两组是从零200 epoch训练的基础重建控制，不应与包含HPGC的完整模型混为同等结构。已有Stage-2D物理predictor可能经历registered/oracle/estimated预训练链，不能只因最终都用于mixed推理，就声称训练历史完全一致。

若需要严格固定“从零200 epoch”的三方训练预算，可在同一入口显式选择 `--experiment physical_cold --train_condition mixed`，以相同初始化、几何、观测、训练和测试协议重跑物理基础控制；默认不会额外训练这一组。

CPU测试覆盖冻结几何与共同初始化、单步调用、Generic中间算子隔离、匹配的终端边界、非零残差oracle，以及两个模型的实际训练和各自100组真实前向测试，并核对了两组100个观测哈希逐个相同。正式数值仍需用服务器数据与权重运行。
