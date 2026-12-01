"""CLI and real inference-control flow, with scalar stand-ins for Torch kernels."""
import __future__
import argparse
import ast
import importlib.util
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("correction_benchmark", ROOT / "benchmark_paviau.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class Tensor:
    device = "cpu"
    def __init__(self, value, shape=(1,103,128,128)):
        self.value, self.shape = float(value), shape
    def clone(self): return Tensor(self.value, self.shape)
    def __add__(self, other): return Tensor(self.value + other.value, self.shape)
    def __sub__(self, other): return Tensor(self.value - other.value, self.shape)


class Process:
    total_steps = 4
    operator = object()
    def __init__(self): self.calls = []
    def terminal_state(self, lr, *, target_size): return Tensor(lr.value)
    def state_at(self, x, t):
        self.calls.append(t)
        return Tensor(x.value * (1 - .1*t))
    def reverse_update(self, x, pred, t):
        return x + self.state_at(pred,t-1) - self.state_at(pred,t)


class Module:
    def eval(self): return self
    def __call__(self, state, *args): return state


def functions_from(path, names, namespace):
    tree=ast.parse(path.read_text())
    body=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in names]
    assert len(body)==len(names)
    exec(compile(ast.Module(body=body,type_ignores=[]),str(path),"exec",
                 flags=__future__.annotations.compiler_flag),namespace)


class CorrectionBenchmarkTests(unittest.TestCase):
    def exercise(self, root, mode=None, *, no_checkpoints=True, tail=()):
        fake_torch=SimpleNamespace(
            no_grad=lambda:lambda fn:fn, long="long", float32="float32",
            full=lambda shape,value,**kw:Tensor(value,shape),
            isfinite=lambda x:SimpleNamespace(all=lambda:math.isfinite(x.value)),
            as_tensor=lambda x,**kw:x,
            load=lambda *a,**kw:{"extra":{"dataset":"PaviaU"}})
        innovation={"torch":fake_torch,"model_predict":lambda model,x,t,msi:Tensor(.8*x.value+.02)}
        functions_from(ROOT/"innovation1.py", {"reconstruct_from_terminal_lr","terminal_residual_correction"}, innovation)
        pipeline=SimpleNamespace()
        def parser(**kw):
            p=argparse.ArgumentParser()
            p.set_defaults(dataset="PaviaU",stage="test",variant="full",test_size=128,patch_size=64,stride=32,
                scale_ratio=4,mtf_nyquist=.2,psf_truncate=3.,srf_interp="pchip",max_translation=4.,
                max_rotation_deg=2.,max_local_px=4.,control_grid=5,min_jacobian=.5,
                geometry_steps=9,diffusion_steps=4,diffusion_base_channels=64,checkpoint_root=str(root),save_name="")
            p.add_argument("--diffusion_output",choices=("state","terminal_correction"),default="state")
            for role in ("refiner","geometry","diffusion"):
                p.add_argument("--"+role+"_checkpoint",default="")
            return p
        pipeline.build_arg_parser=parser
        pipeline._config=lambda args:args
        processes=[]
        def process(cfg):
            value=Process(); processes.append(value); return value
        pipeline.build_progressive_process=process
        pipeline._checkpoint_path=lambda args:str(root/("full_terminal_correction.pth" if args.diffusion_output=="terminal_correction" else "full.pth"))
        chosen=[]
        def resolve(args):
            chosen.append(args.refiner_checkpoint)
            args.geometry_checkpoint=str(root/"geometry.pth")
            args.diffusion_checkpoint=str(root/"diffusion.pth")
            return args
        pipeline._resolve_dataset_checkpoints=resolve
        pipeline._build_frozen_models=lambda *a,**kw:(Module(),Module())
        pipeline._build_projector=lambda *a:Module()
        pipeline._build_refiner=lambda *a:Module()
        pipeline._load_training_checkpoint=lambda *a:(1,0.)
        pipeline.output_mode=lambda args:args.diffusion_output
        pipeline._estimate_geometry=lambda *a,**kw:(None,None)
        pipeline._process_from_estimate=lambda process,*a:process
        pipeline.reconstruct_from_terminal_lr=innovation["reconstruct_from_terminal_lr"]
        pipeline._physical_residual=lambda *a:Tensor(0.)
        pipeline.ranked_msi_heterogeneity=lambda msi:Tensor(0.)
        namespace={"torch":fake_torch,"pipeline":pipeline,"Path":Path}
        functions_from(ROOT/"test_fixed_deformation.py", {"build_predictor"}, namespace)
        def measure(forward, modules, *a,**kw):
            out=forward()
            # This is control-flow coverage, not a hardware FLOPs estimate.
            return dict(parameters=len(modules),test_state_calls=len(processes[-1].calls),test_output=out.value)
        common=dict(runtime=lambda *a:"cpu",load_pair=lambda *a:(Tensor(.4,(1,103,32,32)),Tensor(.5,(1,4,128,128)),Tensor(1.,(4,103))),measure=measure)
        result=root/"result.json"
        cli=["--_pair",str(root/"pair.npz"),"--_result",str(result),"--_runner",str(root/"other.py"),
             "--device","cpu","--cpu_threads","1","--seed","1234","--warmup","0","--repeats","1"]
        if no_checkpoints: cli.append("--no_checkpoints")
        if mode is not None: cli += ["--diffusion_output",mode]
        cli += ["--ours_args",*tail]
        with patch.object(benchmark.runpy,"run_path",return_value=common),patch.object(benchmark,"load_benchmark_predictor",return_value=(namespace["build_predictor"],pipeline)):
            self.assertEqual(benchmark.profile_ours(cli),0)
        return json.loads(result.read_text()),chosen

    def test_correction_is_executed_inside_the_measured_predictor(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            old,_=self.exercise(root,"state")
            corrected,_=self.exercise(root,"terminal_correction")
            self.assertEqual(old["parameters"],corrected["parameters"])
            self.assertEqual(old["test_state_calls"],8)
            self.assertEqual(corrected["test_state_calls"],9)
            self.assertNotEqual(old["test_output"],corrected["test_output"])
            self.assertEqual(corrected["diffusion_output"],"terminal_correction")

    def test_legacy_opaque_args_remain_supported_and_conflicts_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            row,_=self.exercise(root,tail=("--diffusion_output","terminal_correction"))
            self.assertEqual(row["diffusion_output"],"terminal_correction")
            with self.assertRaises(SystemExit):
                self.exercise(root,"state",tail=("--diffusion_output","terminal_correction"))

    def test_default_checkpoint_name_uses_the_requested_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ("full.pth","full_terminal_correction.pth","geometry.pth","diffusion.pth"):
                (root/name).touch()
            row,chosen=self.exercise(root,"terminal_correction",no_checkpoints=False)
            self.assertEqual(chosen,[str(root/"full_terminal_correction.pth")])
            self.assertIn("full_terminal_correction.pth",row["checkpoint"])

    def test_frontend_forwards_the_direct_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); (root/"benchmark_paviau.py").touch()
            with patch.object(benchmark.subprocess,"run",return_value=SimpleNamespace(returncode=0)) as run:
                self.assertEqual(benchmark.main(["--comparison_root",str(root),"--methods","ours",
                    "--no_checkpoints","--diffusion_output","terminal_correction"]),0)
            command=run.call_args.args[0]
            self.assertEqual(command[command.index("--diffusion_output")+1],"terminal_correction")


if __name__=="__main__":
    unittest.main()
