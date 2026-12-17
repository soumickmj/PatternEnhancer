"""Training, fine-tuning, chains, cards and `patternenhancer weights`, on phantoms with tiny networks."""
import json
import math
import shutil
from pathlib import Path

import pytest
import torch
import yaml
from torch.utils.data import default_collate

from patternenhancer.Bridge import Registry, cli, finetune, weights_command  # noqa: F401  registers the commands
from patternenhancer.Bridge.AuxiliaryEngines.ReconEngine import ReconEngine
from patternenhancer.Bridge.MainEngine import Engine
from patternenhancer.Bridge.Registry import Setting, WeightCard, cards, load_engine, save_weight
from patternenhancer.Bridge.Registry.weights import find_card, lineage
from patternenhancer.Engineering.datasets import build_dataset
from patternenhancer.Engineering.peft import apply_method, merge

SIZE = [32, 32]
SETTING = {"modality": "mri", "task": "recon", "dim": "2d", "sampling": "cartesian", "domain": "image", "dtype": "real"}


@pytest.fixture(autouse=True)
def site(tmp_path, monkeypatch):
    """No test sees or writes the real weights, cache and lock file."""
    for name in ("PATTERNENHANCER_WEIGHTS", "PATTERNENHANCER_WEIGHTS_PATH", "PATTERNENHANCER_CACHE"):
        monkeypatch.setenv(name, str(tmp_path / "site" / name.lower()))
    monkeypatch.setattr(cards, "LOCK_FILE", tmp_path / "weights.lock.json")


@pytest.fixture
def recipe(tmp_path):
    """recipe(accel) -> path of a recipe for that acceleration."""
    def write(accel=2, name="tiny", **model):
        config = {
            "recipe": {"status": "experimental", "setting": {**SETTING, "pattern": "equispaced", "params": {"accel": accel}}},
            "model": {"arch": "reconresnet", "arch_args": {"res_blocks": 1, "starting_nfeatures": 4, "res_drop_prob": 0.0},
                      "physics": {"type": "cartesian", "img_size": SIZE}, "lr": 0.003,
                      "pattern": {"type": "equispaced", "accel": accel}, **model},
            "data": {"train": {"type": "phantom", "size": SIZE, "length": 4},
                     "val": {"type": "phantom", "size": SIZE, "length": 2, "seed": 1}, "batch_size": 2},
            "trainer": {"max_epochs": 2, "accelerator": "cpu", "logger": False, "enable_progress_bar": False,
                        "enable_model_summary": False, "log_every_n_steps": 1}}
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config))
        return str(path)

    return write


@pytest.fixture
def parent(tmp_path, recipe):
    Engine([f"--config={recipe()}"], output=tmp_path / "parent").engage()
    return tmp_path / "parent"


def batch(n=2, size=SIZE, **kwargs):
    data = build_dataset({"type": "phantom", "size": size, "length": n, **kwargs})
    return default_collate([data[i] for i in range(n)])


@torch.no_grad()
def same_output(a, b):
    """The relative difference of two weights on one image."""
    x = torch.rand(1, 1, *SIZE, generator=torch.Generator().manual_seed(0))
    return bool((a.net(x) - b.net(x)).abs().max() < 1e-5)


def test_train_writes_a_weight_and_continues_after_an_interruption(tmp_path, recipe):
    config, out = [f"--config={recipe()}"], tmp_path / "run1"
    Engine([*config, "--trainer.max_epochs=1"], output=out).engage()
    shutil.move(out / "model.safetensors", tmp_path / "first.safetensors")  # as if killed after the first epoch
    trainer = Engine(config, output=out).engage().trainer
    assert trainer.current_epoch == 2 and trainer.global_step == 4  # 2 of them from the checkpoint

    engine, card = load_engine(out)
    assert (card.id, card.method, card.parent, card.recipe) == ("reconresnet/run1", "scratch", "", "tiny")
    assert card.setting.params == {"accel": 2} and card.data == "phantom(length=4, size=[32, 32])"
    assert engine.hparams.arch_args["starting_nfeatures"] == 4 and not any(k.startswith("_") for k in engine.hparams)
    assert (engine.train().training_step(batch(), 0)).isfinite()
    with pytest.raises(FileExistsError):
        Engine(config, output=out).engage()

    # the weight is the one with the best validation loss
    best = min((out / "run" / "checkpoints").glob("epoch*.ckpt"), key=lambda p: p.stat().st_mtime)
    state = torch.load(best, weights_only=True)["state_dict"]
    assert all(torch.equal(v, state[f"net.{k}"]) for k, v in engine.net.state_dict().items())


def test_training_without_a_setting_fails_before_it_starts(tmp_path, recipe):
    with pytest.raises(ValueError, match="recipe: "):
        Engine([f"--config={recipe()}", "--recipe={}"], output=tmp_path / "x").engage()


def test_an_overridden_pattern_needs_its_own_setting(tmp_path, recipe):
    config = [f"--config={recipe()}", "--model.pattern.accel=4", "--trainer.max_epochs=1"]
    with pytest.raises(ValueError, match="describe the new setting"):
        Engine(config, output=tmp_path / "x").engage()
    setting = json.dumps({"setting": {**SETTING, "params": {"accel": 4}}})
    Engine([*config, f"--recipe={setting}"], output=tmp_path / "x").engage()
    assert WeightCard.read(tmp_path / "x").setting.params == {"accel": 4}


def test_diverged_training_writes_no_weight(tmp_path, recipe):
    with pytest.raises(ValueError, match="diverged"):
        Engine([f"--config={recipe()}", "--model.lr=1e30", "--data.val=null"], output=tmp_path / "x").engage()
    assert not (tmp_path / "x" / "model.safetensors").exists()
    Engine([f"--config={recipe()}", "--data.val=null"], output=tmp_path / "x").engage()  # not from the broken checkpoint
    assert (tmp_path / "x" / "model.safetensors").exists()


def test_finetune_command(tmp_path, recipe, parent):
    out = tmp_path / "child"
    cli.main(["finetune", "--weight", str(parent), "--config", recipe(4, "harder", norm="none"), "--method", "lora",
              "--rank", "2", "--method-args", "alpha=4", "conv_transpose=train", "--keep-adapter", "--output", str(out),
              "--trainer.max_epochs=1", "--model.lr=0.01"])
    old, old_card = load_engine(parent)
    engine, card = load_engine(out)
    assert card.parent == f"reconresnet/parent@{old_card.sha256[:12]}" and card.method == "lora" and card.recipe == "harder"
    assert card.setting.params == {"accel": 4} and math.isfinite(card.metrics["val_loss"])
    assert engine.hparams.norm == "input" and engine.hparams.lr == 0.01  # the parent's norm, the override's rate
    assert not same_output(engine, old)
    assert engine.net.state_dict().keys() == old.net.state_dict().keys()
    frozen = "intialConv.1.bias"
    assert torch.equal(engine.net.state_dict()[frozen], old.net.state_dict()[frozen])

    adapter, adapter_card = load_engine(out / "adapter")  # finds its parent next to the folder of the child
    assert adapter_card.id == "reconresnet/child-adapter" and adapter_card.parent == card.parent
    assert same_output(adapter, engine)
    assert (out / "adapter" / "model.safetensors").stat().st_size < (out / "model.safetensors").stat().st_size
    assert [c.id for c in lineage(out)] == ["reconresnet/child", "reconresnet/parent"]
    assert [c.id for c in lineage(out / "adapter")] == ["reconresnet/child-adapter", "reconresnet/parent"]


def test_finetune_to_another_architecture(tmp_path, recipe, parent):
    adapt = tmp_path / "adapt.yaml"
    adapt.write_text("adapt: {arch_args: {in_channels: 2, out_channels: 2}, reinit: [intialConv.1, finalconv.1]}")
    out = tmp_path / "complex"
    cli.main(["finetune", "--weight", str(parent), "--config", recipe(), "--method", "norm", "--adapt", str(adapt),
              "--output", str(out), "--model.representation=channels", "--keep-adapter"])
    engine, _ = load_engine(out)
    tensors = engine.net.state_dict()
    old = load_engine(parent)[0].net.state_dict()
    assert tensors["intialConv.1.weight"].shape[1] == 2
    assert torch.equal(tensors["downsam.0.conv_block.0.weight"], old["downsam.0.conv_block.0.weight"])
    adapter = torch.nn.Module.state_dict(load_engine(out / "adapter")[0].net)
    assert all(torch.equal(v, adapter[k]) for k, v in tensors.items())  # new layers are trained, so they are in the adapter
    assert engine.reconstruct(batch()).is_complex()
    with pytest.raises(ValueError, match="another id than its parent"):
        Engine([f"--config={recipe()}"], tmp_path / "y", parent, weight_id="reconresnet/parent").engage()


@pytest.mark.parametrize("share", [False, True])
@torch.no_grad()
def test_complex_network_goes_through_a_weight_folder(tmp_path, share):
    torch.manual_seed(0)
    config = {"arch": "fourier-pdnet", "arch_args": {"n_iterations": 2}, "physics": {"type": "cartesian", "img_size": [16, 16]}}
    engine = ReconEngine(**config).eval()
    for name, p in engine.net.named_parameters():
        if name.endswith("diff_weight"):
            p.fill_(0.5)  # new primal blocks start at 0, and so does the output
    data = {"x0": torch.randn(1, 1, 16, 16, dtype=torch.cfloat)}
    data["y"] = engine.physics.A(data["x0"])
    before = engine.reconstruct(data)
    apply_method(engine.net, {"type": "lora", "rank": 2, "share_iterations": share})
    assert torch.allclose(engine.reconstruct(data), before, rtol=1e-4)
    for p in engine.net.parameters():
        if p.requires_grad:
            p += 0.05 * torch.randn_like(p)
    out = engine.reconstruct(data)
    save_weight(tmp_path / "w", merge(engine.net), config, WeightCard("fourier-pdnet/t", "fourier-pdnet", Setting()))
    loaded, _ = load_engine(tmp_path / "w")
    assert any(t.is_complex() for t in loaded.net.state_dict().values())
    assert not torch.allclose(out, before, rtol=1e-2) and torch.allclose(loaded.reconstruct(data), out, rtol=1e-4)


def test_a_parent_with_another_hash_is_refused(tmp_path, recipe, parent):
    card = WeightCard.read(parent)
    assert find_card(f"{card.id}@{card.sha256[:12]}", near=parent).id == card.id
    with pytest.raises(ValueError, match="not the version"):
        find_card(f"{card.id}@{'0' * 12}", near=parent)
    assert find_card(f"{card.id}@{card.sha256[:8].upper()}", near=parent).id == card.id
    with pytest.raises(ValueError, match="hexadecimal"):  # a mistyped version must not give another one
        find_card(f"{card.id}@v2", near=parent)
    with pytest.raises(KeyError, match="PATTERNENHANCER_WEIGHTS_PATH"):
        find_card(card.id)
    with open(parent / "model.safetensors", "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="has hash"):
        load_engine(parent)


def test_chain(tmp_path, recipe, capsys, monkeypatch):
    first, second = recipe(), recipe(4, "harder")
    (tmp_path / "data.yaml").write_text(yaml.safe_dump({"train": {"type": "phantom", "size": SIZE, "length": 2, "seed": 7}}))
    chain = {"chain": [{"stage": "train", "config": first},
                       {"stage": "finetune", "config": second, "method": {"type": "lora", "rank": 2}},
                       {"stage": "finetune", "data": "data.yaml", "method": "norm-tuning", "id": "final"}]}
    file, out = tmp_path / "chain.yaml", tmp_path / "chained"
    file.write_text(yaml.safe_dump(chain))
    run = ["chain", "--config", str(file), "--output", str(out), "--trainer.max_epochs=1"]
    cli.main(run)
    found = lineage(out / "03-finetune")
    assert [(c.id, c.method) for c in found] == [("reconresnet/final", "norm"), ("reconresnet/chained-02-finetune", "lora"),
                                                 ("reconresnet/chained-01-train", "scratch")]
    monkeypatch.setattr(Registry, "lineage", lineage)
    capsys.readouterr()
    cli.main(["lineage", str(out / "02-finetune")])
    assert capsys.readouterr().out.startswith("reconresnet/chained-02-finetune  [lora]  phantom(")
    assert found[0].recipe == "harder" and "seed=7" in found[0].data  # the recipe of the stage before, other data
    assert [c.parent.split("@")[1] for c in found[:2]] == [c.sha256[:12] for c in found[1:]]

    shutil.rmtree(out / "03-finetune")
    before = (out / "02-finetune" / "model.safetensors").stat().st_mtime_ns
    capsys.readouterr()
    cli.main(run)
    assert capsys.readouterr().out.count("skipped") == 2 and (out / "03-finetune" / "model.safetensors").exists()
    assert (out / "02-finetune" / "model.safetensors").stat().st_mtime_ns == before

    chain["chain"][1]["method"]["rank"] = 3
    file.write_text(yaml.safe_dump(chain))
    with pytest.raises(SystemExit, match="started with another config"):
        cli.main(run)


@pytest.mark.parametrize("stages,message", [
    ([{"stage": "finetune", "config": "R"}], "a chain starts with"), ([{"stage": "train"}], "needs `config`"),
    ([{"stage": "train", "config": "R", "epochs": 3}], "unknown key epochs"),
    ([{"stage": "train", "config": "R"}, {"stage": "finetune", "method": "prompt"}], "unknown method"),
    ([{"stage": "train", "setting": {"modality": "ct", "spokes": 3}}], "0 recipes fit")])
def test_a_wrong_chain_fails_before_it_starts(tmp_path, recipe, stages, message):
    file = tmp_path / "chain.yaml"
    stages = [{**s, "config": recipe()} if s.get("config") else s for s in stages]
    file.write_text(yaml.safe_dump({"chain": stages}))
    with pytest.raises(SystemExit, match=message):
        cli.main(["chain", "--config", str(file), "--output", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_chain_finds_the_recipe_for_a_setting(tmp_path):
    file = tmp_path / "chain.yaml"
    file.write_text(yaml.safe_dump({"chain": [{"stage": "train", "setting": {"mask_file": "1DVarden30", "dtype": "real"}}]}))
    _, plan = finetune.plan_chain(file)
    assert Path(plan[0][1]["config"][0]).stem == "reconresnet-2d-varden1d30"


def test_weights_add_lock_verify(tmp_path, recipe, parent, capsys):
    """From a checkpoint as Lightning writes it, with a loss network next to the model."""
    engine, _ = load_engine(parent)
    state = {f"net.module.{k}": v for k, v in engine.net.state_dict().items()}
    torch.save({"state_dict": {**state, "loss.window": torch.ones(1)}, "epoch": 3}, tmp_path / "old.ckpt")
    root = tmp_path / "weights"
    common = ["--arch", "0", "--recipe", recipe(), "--data", "IXI", "--licence", "Apache-2.0", "--root", str(root)]
    cli.main(["weights", "add", str(tmp_path / "old.ckpt"), "--id", "reconresnet/found", "--notes", "from a disk", *common])
    added, card = load_engine(root / "reconresnet" / "found")
    assert same_output(added, engine) and card.setting.params == {"accel": 2} and card.notes == "from a disk"

    broken = {k: v * math.nan for k, v in engine.net.state_dict().items()}
    torch.save(broken, tmp_path / "broken.ckpt")
    with pytest.raises(SystemExit, match="NaN"):
        cli.main(["weights", "add", str(tmp_path / "broken.ckpt"), "--id", "reconresnet/broken", *common])
    torch.save({k: v for k, v in state.items() if "finalconv" not in k}, tmp_path / "cut.ckpt")
    with pytest.raises(RuntimeError, match="finalconv"):
        cli.main(["weights", "add", str(tmp_path / "cut.ckpt"), "--id", "reconresnet/cut", *common])
    with pytest.raises(SystemExit, match="exists"):
        cli.main(["weights", "add", str(tmp_path / "old.ckpt"), "--id", "reconresnet/found", *common])
    assert [p.name for p in (root / "reconresnet").iterdir()] == ["found"]

    cli.main(["weights", "lock", "--org", "me", "--root", str(root)])
    entry, = json.loads(cards.LOCK_FILE.read_text())["weights"]
    assert (entry["repo"], entry["revision"], entry["sha256"]) == ("me/reconresnet-found", "v1", card.sha256)
    shutil.copytree(parent, root / "reconresnet" / "second", ignore=shutil.ignore_patterns("run"))
    cli.main(["weights", "lock", "--org", "me", "--revision", "v2", "--root", str(root)])
    assert [e["revision"] for e in json.loads(cards.LOCK_FILE.read_text())["weights"]] == ["v1", "v2"]

    capsys.readouterr()
    cli.main(["weights", "verify"])  # the root is not on the search path: only the lock file is known
    assert capsys.readouterr().out.count("not downloaded") == 2


def test_weights_verify_finds_a_changed_file(tmp_path, parent, monkeypatch, capsys):
    monkeypatch.setenv("PATTERNENHANCER_WEIGHTS_PATH", str(tmp_path))
    cli.main(["weights", "verify"])
    assert "reconresnet/parent  ok" in capsys.readouterr().out
    with open(parent / "model.safetensors", "ab") as f:
        f.write(b"x")
    with pytest.raises(SystemExit):
        cli.main(["weights", "verify"])
    assert "WRONG" in capsys.readouterr().out


# ---- the engine

def engine_for(**kwargs):
    torch.manual_seed(0)
    args = {"res_blocks": 1, "starting_nfeatures": 4, "res_drop_prob": 0.0, **kwargs.pop("arch_args", {})}
    return ReconEngine("reconresnet", args, **kwargs)


CHANNELS = {"representation": "channels", "arch_args": {"in_channels": 2, "out_channels": 2, "out_act": None}}
CARTESIAN = {"physics": {"type": "cartesian", "img_size": SIZE}, "pattern": {"type": "equispaced", "accel": 2}}
MULTICOIL = {**CARTESIAN, "physics": {"type": "multicoil", "img_size": SIZE}, "coils": {"coils": 3}}
CT = {"physics": {"type": "ct-parallel", "img_size": SIZE, "n_detectors": 48, "n_angles": 31}, "fine": 1}


@pytest.mark.parametrize("config", [
    {**CARTESIAN, **CHANNELS, "self_supervised": {"type": "ssdu"}}, {**MULTICOIL, **CHANNELS, "self_supervised": {"type": "ssdu"}},
    {**CT, "self_supervised": {"type": "noise2inverse", "splits": 3}}], ids=["ssdu", "ssdu-multicoil", "noise2inverse"])
def test_self_supervised_training_never_reads_the_truth(config):
    engine = engine_for(lr=0.01, norm="input", **config)
    full = engine.measure(batch())
    measured = {k: v for k, v in full.items() if k != "x"}
    optimiser = engine.configure_optimizers()
    engine.log = lambda *args, **kwargs: None
    losses = []
    for _ in range(12):
        optimiser.zero_grad()
        losses.append(engine.training_step(dict(measured), 0))
        losses[-1].backward()
        optimiser.step()
    assert losses[-1] < 0.9 * losses[0]
    engine.validation_step(dict(measured), 0)
    parameter = engine.physics.mask if "mask" in full["params"] else engine.physics.angles
    expected = full["params"]["mask"] if "mask" in full["params"] else torch.arange(31)[None] * 180 / 31
    assert torch.allclose(parameter, expected)  # the operator is given back whole


def test_ssdu_split():
    from patternenhancer.Engineering.losses.self_supervised import SSDU

    mask = (torch.rand(2, 1, 64, 64) < 0.5).float()
    kept, held = SSDU(fraction=0.4, centre=4).split(mask, [1, 2])
    assert torch.equal(kept + held, mask) and not (kept * held).any()
    assert abs(held.sum() / mask.sum() - 0.4) < 0.04
    assert not held[..., 30:34, 30:34].any()
    assert torch.equal(SSDU().split(mask[1:], [2])[1], held[1:])  # the sample's seed alone decides
    assert not torch.equal(SSDU().split(mask[:1], [3])[1], held[:1])


def test_ssdu_loss_is_zero_for_the_truth_and_hides_the_held_points(monkeypatch):
    engine = engine_for(**CARTESIAN, **CHANNELS, norm="none", self_supervised={"type": "ssdu"})
    full = engine.measure(batch())
    seen = []

    def truth(x0):
        seen.append(x0)
        return torch.cat([full["x"], torch.zeros_like(full["x"])], 1)

    monkeypatch.setattr(engine.net, "forward", truth)
    assert engine.self_supervised(engine, full, [1, 2]) < 1e-4
    x0 = torch.complex(*seen[0].chunk(2, 1))
    kept, held = engine.self_supervised.split(full["params"]["mask"].expand(2, 1, *SIZE), [1, 2])
    k = engine.physics.transform(x0)
    assert (k * held).abs().max() < 1e-4 and (k * kept - full["y"] * kept).abs().max() < 1e-4


def test_ssdu_needs_the_phase():
    engine = engine_for(**CARTESIAN, self_supervised={"type": "ssdu"})
    with pytest.raises(ValueError, match="needs the phase"):
        engine.self_supervised(engine, engine.measure(batch()), [1, 2])


def test_noise2inverse_input_and_target_share_no_view(monkeypatch):
    engine = engine_for(**CT, norm="none", self_supervised={"type": "noise2inverse", "splits": 2})
    full = engine.measure(batch())
    marked = {**full, "y": torch.zeros_like(full["y"])}
    marked["y"][..., 1::2] = 1  # seed 1 leaves out the odd views: the input must be blank, the target not
    seen = []
    monkeypatch.setattr(engine.net, "forward", lambda x0: seen.append(x0) or torch.zeros_like(x0))
    assert engine.self_supervised(engine, marked, [1, 1]) > 0 and not seen[0].any()
    assert engine.self_supervised(engine, marked, [2, 2]) == 0 and seen[1].any()


def test_truth_takes_the_form_of_the_output():
    data = batch()
    magnitude, channels = engine_for(**CARTESIAN), engine_for(**CARTESIAN, **CHANNELS)
    mixed = engine_for(**CARTESIAN, representation="channels", arch_args={"in_channels": 2})
    assert torch.equal(magnitude._supervised(dict(data))[2], data["x"])
    _, out, target = channels._supervised(dict(data))
    assert out.is_complex() and torch.equal(target, data["x"].to(torch.cfloat))
    assert torch.equal(mixed._supervised(dict(data))[2], data["x"])
    assert channels.reconstruct(dict(data)).is_complex() and not mixed.reconstruct(dict(data)).is_complex()
    phased = engine_for(**CARTESIAN, **CHANNELS, phase={})
    assert phased._supervised(dict(data))[2].imag.abs().max() > 0.01


def test_legacy_norm_is_undone_with_the_measurements(monkeypatch):
    """The network answers in units of the truth's maximum: x0 has another one, so only `y` tells the scale."""
    x = batch()["x"] * torch.tensor([3.0, 5.0]).view(2, 1, 1, 1)
    engine = engine_for(**CARTESIAN, norm="legacy")
    full = {k: v for k, v in engine.measure({"x": x, "meta": {"seed": [1, 2]}}).items() if k not in ("x", "meta")}

    def answer(scale):
        monkeypatch.setattr(engine.net, "forward", lambda x0: x / scale)

    peaks = x.amax((1, 2, 3), keepdim=True)
    answer(peaks)
    assert torch.allclose(engine.reconstruct(dict(full)), x, rtol=1e-4)
    engine.hparams.dc = "hard"
    assert torch.allclose(engine.reconstruct(dict(full)).abs(), x, atol=1e-3)
    engine.hparams.dc = None
    # slices of one volume share its maximum, and an empty slice gets the scale of the others
    whole = {**full, "meta": {"subject": ["a", "a"], "x_max": torch.ones(2)}}
    answer(peaks.max())
    assert torch.allclose(engine.reconstruct(dict(whole)), x, rtol=1e-4)
    answer(peaks)
    assert not torch.allclose(engine.reconstruct(dict(whole)), x, rtol=1e-2)
    # without measurements the maximum of x0 is all there is
    image = {"x0": full["x0"], "y": None}
    assert torch.allclose(engine.reconstruct(image), x / peaks * full["x0"].abs().amax((1, 2, 3), keepdim=True))


def test_low_resolution_image_from_a_scanner(monkeypatch):
    engine = engine_for(**CARTESIAN)
    monkeypatch.setattr(engine.physics, "encode", lambda image: engine.physics.transform(image) * 2)
    lr = batch()["x"]
    measured = engine.measure({"lr": lr})
    assert torch.allclose(measured["x0"].real, 2 * lr, atol=1e-5)  # init(encode(lr)), nothing simulated
    assert torch.allclose(engine.measure(dict(measured))["y"], measured["y"])


def test_epoch_reaches_the_dataset_before_its_first_item(tmp_path, recipe, monkeypatch):
    from patternenhancer.Engineering.datasets.phantom import Phantom

    monkeypatch.setattr(Phantom, "epoch", torch.zeros((), dtype=torch.int64).share_memory_(), raising=False)
    monkeypatch.setattr(Phantom, "set_epoch", lambda self, epoch: self.epoch.fill_(epoch), raising=False)
    original, seen = Phantom.__getitem__, []

    def item(self, i):
        out = original(self, i)
        out["meta"]["epoch"] = int(self.epoch)
        return out

    def step(self, batch, _):
        seen.append((self.current_epoch, *batch["meta"]["epoch"].tolist()))
        return self._supervised(self.measure(batch))[0]

    monkeypatch.setattr(Phantom, "__getitem__", item)
    monkeypatch.setattr(ReconEngine, "training_step", step)
    config = [f"--config={recipe()}", "--data.val=null"]
    Engine([*config, "--trainer.max_epochs=2"], output=tmp_path / "a").engage()
    (tmp_path / "a" / "model.safetensors").unlink()
    Phantom.epoch.fill_(0)
    Engine([*config, "--trainer.max_epochs=4"], output=tmp_path / "a").engage()  # also after a restart
    assert seen == [(e, e, e) for e in range(4) for _ in range(2)]


def test_motion_simulator():
    engine = engine_for(pattern={"type": "motion", "segments": 4, "degrees": 5.0})
    data = batch()
    out, _, inputs, _ = engine(data)
    assert inputs["x0"].is_complex() and not torch.allclose(inputs["x0"].abs(), data["x"], atol=1e-2)
    assert engine.training_step(data, 0).isfinite()
    with pytest.raises(ValueError, match="leave `physics` out"):
        engine_for(pattern={"type": "motion"}, physics=CARTESIAN["physics"])


def test_recipe_parameters_are_merged_into_the_setting(tmp_path):
    from patternenhancer.Bridge.MainEngine import _setting

    file = tmp_path / "r.yaml"
    file.write_text("recipe: {setting: {modality: mri, sampling: radial, params: {spokes: 60, anatomy: brain}}}")
    merged = _setting({"params": {"spokes": 30}}, f"--config={file}")
    assert merged == {"modality": "mri", "sampling": "radial", "params": {"spokes": 30, "anatomy": "brain"}}
    assert _setting({"modality": "ct"}, f"--config={file}") == {"modality": "ct"}


def test_the_loss_is_computed_in_full_precision():
    from patternenhancer.Bridge.AuxiliaryEngines.ReconEngine import ReconEngine

    engine = ReconEngine("reconresnet", {"res_blocks": 1, "starting_nfeatures": 4, "out_act": None}, loss="ssim", norm="none")
    engine.net = torch.nn.Identity()
    x = 0.5 + 0.004 * torch.rand(1, 1, 32, 32)
    batch = {"x": x, "x0": x * 1.001, "y": None, "meta": {}}
    exact = engine._supervised(batch)[0]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.allclose(engine._supervised(batch)[0], exact, atol=1e-6)


def test_new_input_channels_take_the_recipes_representation(tmp_path, recipe, parent):
    """Self-supervised fine-tuning of a magnitude weight on real and imaginary channels."""
    adapt = {"arch_args": {"in_channels": 2, "out_channels": 2}, "reinit": ["intialConv.1", "finalconv.1"]}
    cli_ = Engine([f"--config={recipe(phase={}, representation='channels')}"], output=tmp_path / "ssl", parent=parent, adapt=adapt,
                  method={"type": "self-supervised"}).engage()
    assert cli_.model.hparams.representation == "channels" and cli_.model.self_supervised is not None
    assert (tmp_path / "ssl" / "model.safetensors").exists()


def test_ssim_loss_names_a_wrong_channel_number():
    from patternenhancer.Engineering.losses import build_loss

    with pytest.raises(ValueError, match="l1 for"):
        build_loss("ssim")(torch.rand(1, 2, 16, 16), torch.rand(1, 2, 16, 16))
    assert build_loss({"type": "ssim", "channels": 2})(torch.ones(1, 2, 16, 16), torch.ones(1, 2, 16, 16)) == 0
