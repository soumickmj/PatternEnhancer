"""The page of `patternenhancer gui` (command.py): a local Gradio app that builds and runs `patternenhancer` command lines and reads files."""
import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"  # before gradio is imported

from pathlib import Path  # noqa: E402

import gradio as gr  # noqa: E402

from patternenhancer.Bridge.Registry import recipes, weight_cards  # noqa: E402
from patternenhancer.Bridge.Registry.setting import AXES, PATTERNS  # noqa: E402

from . import actions as A  # noqa: E402
from . import panels as P  # noqa: E402

NOTICE = "**Research use only. Not a medical device.** Do not use the results for diagnosis or treatment."
LAUNCH = ("backend", "gpus", "cpus", "time", "mem", "partition", "name", "container")
RUN_FIELDS = ("action", "inputs", "weight", "config", "output", "method", "rank", "device", "extra", *LAUNCH, *A.AXIS_NAMES, "params")


def run_form(vals):
    return dict(zip(RUN_FIELDS, vals))


# Run tab callbacks; `roots` is bound by build_app
def preview_command(roots, *vals):
    argv, _ = A.build_run(roots, run_form(vals))
    return A.command_line(argv), ""


def preview_script(roots, *vals):
    f = run_form(vals)
    argv, out = A.build_run(roots, f)
    full = A.wrap_launch(roots, f, argv, out, dry=True)
    code, script, err = A.capture(full)
    if code:
        raise RuntimeError(err.strip().splitlines()[-1] if err.strip() else "launch failed")
    return A.command_line(full), script


def run_here(roots, *vals):
    argv, out = A.build_run(roots, run_form(vals))
    return A.start(argv, out)


def send_to_scheduler(roots, *vals):
    f = run_form(vals)
    argv, out = A.build_run(roots, f)
    return A.start(A.wrap_launch(roots, f, argv, out), out)


def simulate_all(roots, config, inputs, output, seed, count):
    argv, out = A.build_simulate(roots, config, inputs, output, seed, count)
    return A.start(argv, out)


def explorer_paths(roots, picked):
    return "\n".join(str(Path(p) if Path(p).is_absolute() else roots[0] / p) for p in picked or [])


def bound(fn, roots):
    def callback(*args):
        return fn(roots, *args)

    return callback


def build_app(roots):
    roots = [Path(r).resolve() for r in roots]
    cards, known = sorted(weight_cards()), sorted(recipes())
    with gr.Blocks(title="PatternEnhancer", analytics_enabled=False) as app:
        gr.Markdown(f"# PatternEnhancer\n{NOTICE}\n\nFiles are read and written only under: "
                    + ", ".join(f"`{r}`" for r in roots))
        with gr.Tab("Find"):
            with gr.Row():  # wraps to as many rows as the window needs
                axes = [gr.Dropdown([*v], value=None, label=a, min_width=220)
                        for a, v in {**AXES, "pattern": PATTERNS}.items()]
            params = gr.Textbox(label="parameters, one KEY=VALUE per line (fraction=0.3)", lines=2)
            find_button = gr.Button("Find", variant="primary")
            find_cmd = gr.Textbox(label="same query on the command line", buttons=["copy"], interactive=False)
            ready = gr.Dataframe(headers=["id", "arch", "data", "method", "licence"], label="Ready weights (infer)")
            near = gr.Dataframe(headers=["id", "distance", "arch", "data", "method"], label="Fine-tunable weights, nearest first")
            found = gr.Dataframe(headers=["recipe", "status", "arch"], label="Recipes (train)")
            possible = gr.Dataframe(headers=["architecture", "paper"], label="Possible, untested architectures")
            pick = gr.Dropdown([], label="Details of", allow_custom_value=True)
            details = gr.JSON(label="card")
            find_button.click(P.find, [*axes, params], [ready, near, found, possible, find_cmd, pick], api_name="find")
            pick.change(P.card_details, pick, details, api_name="details")

        with gr.Tab("Run"):
            gr.Markdown("The setting chosen under Find goes with the command: `infer` refuses a weight trained for another one.")
            form = {"action": gr.Radio(["infer", "finetune", "train"], value="infer", label="action"),
                    "inputs": gr.Textbox(label="input files or DICOM folders, one per line", lines=3),
                    "weight": gr.Dropdown(cards, value=None, allow_custom_value=True, label="weight id, or weight folder"),
                    "config": gr.Dropdown(known, value=None, allow_custom_value=True, label="recipe (finetune, train) or YAML file"),
                    "output": gr.Textbox(label="output folder (a file name when infer has one input)")}
            with gr.Row():
                form |= {
                    "method": gr.Dropdown(["full", "partial", "norm", "lora", "dora", "ia3", "loha", "lokr", "oft", "self-supervised"], value="full",
                                          label="fine-tuning method"),
                    "rank": gr.Number(label="rank (lora and relatives; 0 = default)", precision=0),
                    "device": gr.Textbox(label="device (cuda, cpu; empty = automatic)"),
                    "extra": gr.Textbox(label="extra options as --key=value (train, finetune), for example --trainer.max_epochs=1")}
            with gr.Accordion("Pick files on the server", open=False):
                explorer = gr.FileExplorer(root_dir=str(roots[0]), file_count="multiple", label=f"under {roots[0]}")
                explorer.change(bound(explorer_paths, roots), explorer, form["inputs"], api_name=False)
            with gr.Accordion("Launcher", open=False), gr.Row():
                launch = {"backend": gr.Dropdown(["slurm", "pbs", "lsf", "local", "auto"], value="slurm", label="backend"),
                          "gpus": gr.Number(1, label="GPUs", precision=0), "cpus": gr.Number(4, label="CPUs", precision=0),
                          "time": gr.Textbox("24:00:00", label="time"), "mem": gr.Textbox("16G", label="memory"),
                          "partition": gr.Textbox(label="partition"), "name": gr.Textbox("patternenhancer", label="job name"),
                          "container": gr.Textbox(label="container image (.sif), optional")}
            form.update(launch)
            run_inputs = [{**form, **dict(zip(A.AXIS_NAMES, axes)), "params": params}[k] for k in RUN_FIELDS]
            with gr.Row():
                show = gr.Button("Show command")
                dry = gr.Button("Dry-run job script")
                here = gr.Button("Run here", variant="primary")
                send = gr.Button("Send to SLURM")
            script = gr.Textbox(label="job script (dry run)", lines=10, buttons=["copy"], interactive=False)

        with gr.Tab("Simulate"):
            s_config = gr.Dropdown(known, value=None, allow_custom_value=True, label="recipe or YAML file")
            s_input = gr.Textbox(label="input files or folders, one per line (the first one is previewed)", lines=2)
            with gr.Row():
                s_phantom = gr.Checkbox(label="use the phantom for the preview")
                s_slice = gr.Number(0, label="slice", precision=0)
                s_seed = gr.Number(1701, label="seed", precision=0)
                s_count = gr.Number(1, label="simulations per volume", precision=0)
            s_output = gr.Textbox(label="output folder for the whole set (new)")
            with gr.Row():
                s_preview = gr.Button("Preview one slice")
                s_run = gr.Button("Simulate the whole set", variant="primary")
            s_plot, s_note = gr.Plot(label="x, mask or measurement, x0, difference"), gr.Textbox(label="preview", interactive=False)
            s_preview.click(bound(lambda roots, c, i, ph, n, sd: P.preview(roots, c, (A.lines(i) or [""])[0], ph, n, sd), roots),
                            [s_config, s_input, s_phantom, s_slice, s_seed], [s_plot, s_note], api_name="preview")

        with gr.Tab("Configure"):
            c_recipe = gr.Dropdown(known, value=None, label="start from a recipe")
            c_text = gr.Code(language="yaml", label="config", lines=25)
            with gr.Row():
                c_form = [gr.Number(label="trainer.max_epochs"), gr.Number(label="model.lr"), gr.Number(label="data.batch_size")]
            with gr.Row():
                c_apply = gr.Button("Apply fields to the YAML")
                c_check = gr.Button("Validate (--print_config)")
            c_path = gr.Textbox(label="save to (YAML file under the allowed folders)")
            c_over = gr.Checkbox(label="overwrite if the file exists")
            c_save = gr.Button("Save", variant="primary")
            c_note = gr.Textbox(label="result", lines=6, interactive=False, buttons=["copy"])
            c_recipe.change(bound(P.load_recipe, roots), c_recipe, [c_text, *c_form], api_name=False)
            c_apply.click(P.apply_form, [c_text, *c_form], c_text, api_name="apply_form")
            c_check.click(P.validate, c_text, c_note, api_name="validate")
            c_save.click(bound(P.save_config, roots), [c_path, c_text, c_over], c_note, api_name="save_config")

        with gr.Tab("View"):
            v_paths = [gr.Textbox(label=n) for n in ("input", "output", "reference (optional)")]
            with gr.Row():
                v_axis = gr.Radio([0, 1, 2], value=0, label="axis")
                v_slice = gr.Slider(0, 1, value=0, step=1, label="slice")
                v_level = gr.Number(0, label="window level")
                v_width = gr.Number(0, label="window width (0 = automatic; for HU try 400 / 40)")
            v_load = gr.Button("Load", variant="primary")
            v_info = gr.Textbox(label="loaded", interactive=False)
            v_plot, v_metrics = gr.Plot(), gr.JSON(label="metrics (Engineering/metrics, on this slice)")
            v_inputs = [*v_paths, v_axis, v_slice, v_level, v_width]
            outputs, render = [v_plot, v_metrics], bound(P.view, roots)
            v_load.click(bound(P.volume_info, roots), [v_axis, *v_paths], [v_slice, v_info], api_name="load").then(
                render, v_inputs, outputs, api_name=False)
            v_slice.release(render, v_inputs, outputs, api_name="view")
            for trigger in (v_level.submit, v_width.submit):
                trigger(render, v_inputs, outputs, api_name=False)
            v_axis.change(bound(P.volume_info, roots), [v_axis, *v_paths], [v_slice, v_info], api_name=False).then(
                render, v_inputs, outputs, api_name=False)

        with gr.Group():
            cmd = gr.Textbox(label="command line (copy to repeat by hand)", buttons=["copy"], interactive=False)
            log = gr.Textbox(label="log", lines=14, interactive=False, autoscroll=True)
            stop = gr.Button("Cancel the running job")
        for button, fn in ((show, preview_command), (here, run_here), (send, send_to_scheduler)):
            button.click(bound(fn, roots), run_inputs, cmd, api_name=False)
        dry.click(bound(preview_script, roots), run_inputs, [cmd, script], api_name=False)
        s_run.click(bound(simulate_all, roots), [s_config, s_input, s_output, s_seed, s_count], cmd, api_name=False)
        stop.click(A.cancel, None, log, api_name=False)
        gr.Timer(1.0).tick(A.tail, None, log, api_name=False)
    return app
