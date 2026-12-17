"""The paper roster: which models every table, figure and finding reports, and their labels.

One list for all S5 scripts, so a model added here reaches every artifact at once instead of
the headline tables drifting ahead of the analyses. The post-training arms (pi0.5-dpo,
pi0.5-recap, pi0.5-rft-f) are not roster models; they appear only in the post-training section.
"""

LIBERO_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
ROBOCASA_SUITE = "robocasa365_atomic_seen"

LIBERO_MODELS = (
    "openvla-7b", "smolvla", "pi0-fast", "pi0", "gr00t-n1.7", "univla", "cosmos-policy-2b",
    "internvla-m1", "pi0.5", "simvla", "gr00t-n1.6", "x-vla", "vlanext", "vla-adapter",
    "openvla-oft-7b", "molmoact2", "pi-rl-libero-130", "ript-vla-7b",
)
ROBOCASA_MODELS = (
    "pi0", "pi0.5", "gr00t-n1.5", "rldx-1-ft-rc365",
    "gigaworld-policy-0.1", "gr00t-n1.6", "prts", "worlddreamer", "xiaomi-robotics-1",
)
# Evaluated on one shared seed sequence; the rest of ROBOCASA_MODELS used an independently drawn one.
ROBOCASA_SHARED_SEED = ("pi0", "pi0.5", "gr00t-n1.5", "rldx-1-ft-rc365")

MODEL_LABEL = {
    "openvla-7b": "OpenVLA-7B",
    "smolvla": "SmolVLA",
    "pi0-fast": r"$\pi_0$-FAST",
    "pi0": r"$\pi_0$",
    "gr00t-n1.7": "GR00T-N1.7",
    "univla": "UniVLA",
    "cosmos-policy-2b": "Cosmos-Policy-2B",
    "internvla-m1": "InternVLA-M1",
    "pi0.5": r"$\pi_{0.5}$",
    "simvla": "SimVLA",
    "gr00t-n1.6": "GR00T-N1.6",
    "x-vla": "X-VLA",
    "vlanext": "VLANeXt",
    "vla-adapter": "VLA-Adapter",
    "openvla-oft-7b": "OpenVLA-OFT-7B",
    "molmoact2": "MolmoAct2",
    "pi-rl-libero-130": r"$\pi$-RL-130",
    "ript-vla-7b": "RIPT-VLA-7B",
    "gr00t-n1.5": "GR00T-N1.5",
    "rldx-1-ft-rc365": "RLDX-1-FT-RC365",
    "gigaworld-policy-0.1": "GigaWorld-Policy-0.1",
    "prts": "PRTS",
    "worlddreamer": "WorldDreamer",
    "xiaomi-robotics-1": "Xiaomi-Robotics-1",
}
