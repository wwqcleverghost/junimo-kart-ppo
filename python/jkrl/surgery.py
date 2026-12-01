"""网络手术：把旧模型（输入 623 维）的权重搬到新模型（输入 626 维）里，不用从头训练。

做法：
    形状一样的参数直接复制；
    第一层权重矩阵（256 × 623 → 256 × 626）：前 623 列复制旧的，多出来的 3 列全部设成 0。
因为新输入乘的是 0，新网络一开始算出来的结果和旧网络完全一样（等于什么都没忘），
之后在训练中，这 3 列权重会从 0 慢慢学出合适的值，网络就学会用新信息了。

只在主进程 import（会加载 PyTorch / SB3）。
"""
from __future__ import annotations


def transplant(new_model, old_path: str, device: str = "cpu") -> dict:
    import torch
    from stable_baselines3 import PPO

    old = PPO.load(old_path, device=device)
    old_sd = old.policy.state_dict()
    new_sd = new_model.policy.state_dict()
    report = {"copied": 0, "padded": []}
    for key, v_new in new_sd.items():
        v_old = old_sd[key]
        if v_old.shape == v_new.shape:
            new_sd[key] = v_old.clone().to(v_new.device)
            report["copied"] += 1
        elif (v_old.dim() == 2 and v_old.shape[0] == v_new.shape[0]
              and v_old.shape[1] < v_new.shape[1]):
            w = torch.zeros_like(v_new)
            w[:, : v_old.shape[1]] = v_old.to(v_new.device)
            new_sd[key] = w
            report["padded"].append(f"{key} {tuple(v_old.shape)}→{tuple(v_new.shape)}")
        else:
            raise ValueError(f"无法搬运 {key}: {tuple(v_old.shape)} → {tuple(v_new.shape)}")
    new_model.policy.load_state_dict(new_sd)
    new_model.num_timesteps = old.num_timesteps   # 步数接着算
    report["old_steps"] = old.num_timesteps
    return report
