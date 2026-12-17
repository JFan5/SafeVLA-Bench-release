"""CPU autoregressive oracle: token positions, sampling distribution and decode."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from PIL import Image
from safevla.training.openvla_policy import OpenVLAConfig, OpenVLAPolicy, action_token_ids_to_continuous


class Inputs(dict):
    def to(self, *args, **kwargs):
        return self


class Processor:
    tokenizer = SimpleNamespace(pad_token_id=0)

    def __call__(self, prompt, image):
        return Inputs(input_ids=torch.tensor([[1, 2] + [3] * (len(prompt) % 3)]),
                      pixel_values=torch.zeros(1, 3, 2, 2))


class AutoregressiveModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.arange(8, dtype=torch.float32) * .1)
        self.dropout = torch.nn.Dropout(.5)
        self.vocab_size = 8
        self.bin_centers = np.linspace(-.8, .8, 7)
        self.seen_generation = None

    def get_action_dim(self, key):
        return 7

    def get_action_stats(self, key):
        return {"q01": [-2.] * 7, "q99": [2.] * 7, "mask": [True] * 6 + [False]}

    def conditional(self, previous):
        return self.dropout(self.bias) + torch.nn.functional.one_hot(previous % 8, 8).float()

    def forward(self, input_ids, **kw):
        assert kw["use_cache"] is False
        logits = self.conditional(input_ids)
        # Mimic Prismatic's insertion after BOS.
        logits = torch.cat([logits[:, :1], torch.zeros(len(input_ids), 2, 8), logits[:, 1:]], dim=1)
        return SimpleNamespace(logits=logits)

    def generate(self, ids, pixel_values, generation_config):
        cfg = self.seen_generation = generation_config
        assert cfg.top_k == 0 and cfg.top_p == 1 and cfg.eos_token_id == []
        scores = []
        for _ in range(cfg.max_new_tokens):
            logits = self.conditional(ids[:, -1]) / cfg.temperature
            tid = torch.multinomial(logits.softmax(-1), 1)
            scores.append(logits)
            ids = torch.cat([ids, tid], dim=1)
        return SimpleNamespace(sequences=ids, scores=scores)


@pytest.mark.parametrize("temperature", [.7, 1., 1.4])
def test_sampled_logprob_matches_replay_and_action_decode(temperature):
    torch.manual_seed(42)
    model = AutoregressiveModel()
    pol = OpenVLAPolicy(model, Processor(), OpenVLAConfig(device="cpu", dtype=torch.float32,
                                                        temperature=temperature))
    image = Image.new("RGB", (2, 2))
    instructions = ["pick cup", "pick the red cup and place it here"]
    steps = [pol.act(image, text) for text in instructions]
    logp = pol.compute_logprobs([image]*2, instructions, torch.tensor(np.stack([s.token_ids for s in steps])))
    np.testing.assert_allclose(logp.detach(), np.stack([s.token_logprobs for s in steps]), atol=1e-6)
    for step in steps:
        expected = action_token_ids_to_continuous(step.token_ids, model, pol.cfg.unnorm_key)
        np.testing.assert_allclose(step.action, expected, atol=1e-6)
        assert step.logprob == pytest.approx(sum(step.token_logprobs))
    logp.sum().backward()
    assert model.bias.grad.abs().sum() > 0 and model.training


def test_unnormalization_mask_and_clipped_token_bins():
    model = AutoregressiveModel()
    tokens = np.array([7, 1, 0, 20, 7, 1, 7])
    result = action_token_ids_to_continuous(tokens, model, "x")
    np.testing.assert_allclose(result, [-1.6, 1.6, 1.6, -1.6, -1.6, 1.6, -.8])


def test_loader_pins_cross_repository_code_separately(monkeypatch):
    import transformers
    import transformers.dynamic_module_utils
    calls = {}
    model_config = SimpleNamespace(auto_map={"AutoModelForVision2Seq": "other/repo--modeling.Model"})
    def processor(*args, **kwargs):
        calls["processor"] = kwargs
        return Processor()
    def config(*args, **kwargs):
        calls["config"] = kwargs
        return model_config
    class ModelLoader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            calls["weights"] = kwargs
            return AutoregressiveModel()
    def dynamic(*args, **kwargs):
        calls["code"] = kwargs
        return ModelLoader
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", processor)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", config)
    monkeypatch.setattr(transformers.dynamic_module_utils, "get_class_from_dynamic_module", dynamic)
    OpenVLAPolicy.load(OpenVLAConfig(device="cpu", revision="weights-commit", code_revision="code-commit"))
    for key in ("processor", "config", "code"):
        assert calls[key]["revision"] == "weights-commit"
        assert calls[key]["code_revision"] == "code-commit"
    assert calls["weights"]["revision"] == "weights-commit"
    assert calls["weights"]["config"] is model_config


def test_transformers_cannot_backfill_eos_or_mask_sampling_distribution():
    from transformers import LlamaConfig, LlamaForCausalLM
    oracle = AutoregressiveModel()
    policy = OpenVLAPolicy(oracle, Processor(), OpenVLAConfig(device="cpu", dtype=torch.float32))
    policy.act(Image.new("RGB", (2, 2)), "pick cup")
    generation = oracle.seen_generation
    generation.do_sample = False
    generation.pad_token_id = 7
    lm = LlamaForCausalLM(LlamaConfig(vocab_size=8, hidden_size=8, intermediate_size=16,
                                    num_hidden_layers=1, num_attention_heads=2,
                                    eos_token_id=0, pad_token_id=7)).eval()
    with torch.no_grad():
        for p in lm.parameters():
            p.zero_()
        generated = lm.generate(torch.tensor([[1, 2]]), generation_config=generation)
    # Greedy output is EOS=0 at every step: back-filling EOS would stop at one.
    assert len(generated.scores) == 7
    assert generated.sequences[0, -7:].tolist() == [0]*7
    for logits in generated.scores:
        torch.testing.assert_close(logits.softmax(-1), torch.full((1, 8), .125))
